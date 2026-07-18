"""Rolling-horizon mixed-integer optimisation for a synthetic logistics network.

The implementation is deliberately self-contained. It does not use company data,
company location names, contractual rates, capacity figures, or internal rules.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Set, Tuple

import pulp


InventoryKey = Tuple[str, str]
BacklogKey = Tuple[str, str]


@dataclass
class SimulationState:
    """State passed from one rolling-horizon solve to the next."""

    inventory: Dict[InventoryKey, float]
    backlog: Dict[BacklogKey, float]
    collected_containers: Set[str]


def _read_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_case(data_dir: Path) -> dict:
    """Load and validate the small synthetic example dataset."""

    data_dir = Path(data_dir)
    with (data_dir / "network.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    skus = {
        row["sku"]: {"unit_volume_cbm": float(row["unit_volume_cbm"])}
        for row in _read_csv(data_dir / "skus.csv")
    }

    containers: Dict[str, dict] = {}
    for row in _read_csv(data_dir / "containers.csv"):
        containers[row["container_id"]] = {
            "arrival_day": int(row["arrival_day"]),
            "free_storage_days": int(row["free_storage_days"]),
            "latest_collection_day": int(row["latest_collection_day"]),
            "contents": {},
        }

    for row in _read_csv(data_dir / "container_contents.csv"):
        container_id = row["container_id"]
        sku = row["sku"]
        if container_id not in containers:
            raise ValueError(f"Unknown container in contents file: {container_id}")
        if sku not in skus:
            raise ValueError(f"Unknown SKU in contents file: {sku}")
        containers[container_id]["contents"][sku] = float(row["quantity"])

    demand = {}
    for row in _read_csv(data_dir / "demand.csv"):
        key = (int(row["day"]), row["sku"], row["demand_node"])
        demand[key] = {
            "confirmed": float(row["confirmed"]),
            "random_forecast": float(row["random_forecast"]),
            "random_realized": float(row["random_realized"]),
        }

    initial_inventory = {}
    for row in _read_csv(data_dir / "initial_inventory.csv"):
        initial_inventory[(row["sku"], row["location"])] = float(row["quantity"])

    locations = config["locations"]
    internal_locations = [
        location
        for location, values in locations.items()
        if values["kind"] == "internal"
    ]
    external_locations = [
        location
        for location, values in locations.items()
        if values["kind"] == "external"
    ]
    if len(external_locations) != 1:
        raise ValueError("The example expects exactly one external-storage node")

    for container_id, container in containers.items():
        if not container["contents"]:
            raise ValueError(f"Container {container_id} has no SKU contents")
        if container["latest_collection_day"] < container["arrival_day"]:
            raise ValueError(f"Invalid collection dates for {container_id}")

    return {
        "config": config,
        "skus": skus,
        "containers": containers,
        "demand": demand,
        "initial_inventory": initial_inventory,
        "locations": list(locations),
        "internal_locations": internal_locations,
        "external_location": external_locations[0],
    }


def _container_volume(case: Mapping, container: Mapping) -> float:
    return sum(
        quantity * case["skus"][sku]["unit_volume_cbm"]
        for sku, quantity in container["contents"].items()
    )


def _demand_value(case: Mapping, day: int, sku: str, node: str, current_day: int) -> float:
    row = case["demand"].get(
        (day, sku, node),
        {"confirmed": 0.0, "random_forecast": 0.0, "random_realized": 0.0},
    )
    random_component = (
        row["random_realized"] if day == current_day else row["random_forecast"]
    )
    return row["confirmed"] + random_component


def _routes(case: Mapping) -> List[Tuple[str, str]]:
    internal = case["internal_locations"]
    external = case["external_location"]
    routes = [
        (origin, destination)
        for origin in internal
        for destination in internal
        if origin != destination
    ]
    routes.extend((external, destination) for destination in internal)
    return routes


def _value(variable: pulp.LpVariable) -> float:
    value = pulp.value(variable)
    return 0.0 if value is None else float(value)


def solve_horizon(
    case: Mapping,
    state: SimulationState,
    current_day: int,
    horizon_days: int,
    solver_message: bool = False,
) -> Tuple[SimulationState, dict, float]:
    """Optimise a horizon and implement only its first-day decisions."""

    config = case["config"]
    costs = config["costs"]
    final_day = config["planning_days"]
    days = list(range(current_day, min(final_day, current_day + horizon_days - 1) + 1))
    skus = list(case["skus"])
    locations = case["locations"]
    internal = case["internal_locations"]
    external = case["external_location"]
    routes = _routes(case)

    remaining_containers = {
        container_id: container
        for container_id, container in case["containers"].items()
        if container_id not in state.collected_containers
    }
    for container_id, container in remaining_containers.items():
        if current_day > container["latest_collection_day"]:
            raise RuntimeError(f"Collection deadline passed for {container_id}")

    problem = pulp.LpProblem(f"rolling_horizon_day_{current_day}", pulp.LpMinimize)

    collect = {}
    for container_id, container in remaining_containers.items():
        for location in locations:
            for day in days:
                if container["arrival_day"] <= day <= container["latest_collection_day"]:
                    key = (container_id, location, day)
                    collect[key] = pulp.LpVariable(
                        f"collect__{container_id}__{location}__{day}", cat="Binary"
                    )

    move = {
        (sku, origin, destination, day): pulp.LpVariable(
            f"move__{sku}__{origin}__{destination}__{day}", lowBound=0
        )
        for sku in skus
        for origin, destination in routes
        for day in days
    }
    inventory = {
        (sku, location, day): pulp.LpVariable(
            f"inventory__{sku}__{location}__{day}", lowBound=0
        )
        for sku in skus
        for location in locations
        for day in days
    }
    served = {
        (sku, node, day): pulp.LpVariable(
            f"served__{sku}__{node}__{day}", lowBound=0
        )
        for sku in skus
        for node in internal
        for day in days
    }
    backlog = {
        (sku, node, day): pulp.LpVariable(
            f"backlog__{sku}__{node}__{day}", lowBound=0
        )
        for sku in skus
        for node in internal
        for day in days
    }

    for container_id, container in remaining_containers.items():
        options = [
            variable
            for (candidate, _location, _day), variable in collect.items()
            if candidate == container_id
        ]
        if container["latest_collection_day"] <= days[-1]:
            problem += pulp.lpSum(options) == 1, f"collect_by_deadline__{container_id}"
        else:
            problem += pulp.lpSum(options) <= 1, f"collect_at_most_once__{container_id}"

    for day_index, day in enumerate(days):
        previous_day = days[day_index - 1] if day_index > 0 else None

        for sku in skus:
            for location in locations:
                previous_inventory = (
                    state.inventory.get((sku, location), 0.0)
                    if previous_day is None
                    else inventory[(sku, location, previous_day)]
                )
                collected_quantity = pulp.lpSum(
                    container["contents"].get(sku, 0.0)
                    * collect.get((container_id, location, day), 0.0)
                    for container_id, container in remaining_containers.items()
                )
                movement_in = pulp.lpSum(
                    move[(sku, origin, destination, day)]
                    for origin, destination in routes
                    if destination == location
                )
                movement_out = pulp.lpSum(
                    move[(sku, origin, destination, day)]
                    for origin, destination in routes
                    if origin == location
                )
                fulfilment = served[(sku, location, day)] if location in internal else 0.0
                problem += (
                    inventory[(sku, location, day)]
                    == previous_inventory
                    + collected_quantity
                    + movement_in
                    - movement_out
                    - fulfilment
                ), f"inventory_balance__{sku}__{location}__{day}"

            for node in internal:
                previous_backlog = (
                    state.backlog.get((sku, node), 0.0)
                    if previous_day is None
                    else backlog[(sku, node, previous_day)]
                )
                planned_demand = _demand_value(case, day, sku, node, current_day)
                problem += (
                    backlog[(sku, node, day)]
                    == previous_backlog + planned_demand - served[(sku, node, day)]
                ), f"backlog_balance__{sku}__{node}__{day}"

        for location in locations:
            capacity = config["locations"][location]["capacity_cbm"]
            problem += (
                pulp.lpSum(
                    case["skus"][sku]["unit_volume_cbm"]
                    * inventory[(sku, location, day)]
                    for sku in skus
                )
                <= capacity
            ), f"storage_capacity__{location}__{day}"

            collection_volume = pulp.lpSum(
                _container_volume(case, container)
                * collect.get((container_id, location, day), 0.0)
                for container_id, container in remaining_containers.items()
            )
            movement_volume = pulp.lpSum(
                case["skus"][sku]["unit_volume_cbm"]
                * move[(sku, origin, destination, day)]
                for sku in skus
                for origin, destination in routes
                if destination == location
            )
            receiving_capacity = config["locations"][location]["daily_receiving_cbm"]
            problem += (
                collection_volume + movement_volume <= receiving_capacity
            ), f"receiving_capacity__{location}__{day}"

        problem += (
            pulp.lpSum(
                case["skus"][sku]["unit_volume_cbm"]
                * move[(sku, origin, destination, day)]
                for sku in skus
                for origin, destination in routes
                if origin in internal
            )
            <= config["internal_transfer_capacity_cbm_per_day"]
        ), f"internal_transfer_capacity__{day}"

        problem += (
            pulp.lpSum(
                case["skus"][sku]["unit_volume_cbm"]
                * move[(sku, origin, destination, day)]
                for sku in skus
                for origin, destination in routes
                if origin == external
            )
            <= config["external_retrieval_capacity_cbm_per_day"]
        ), f"external_retrieval_capacity__{day}"

    objective_terms = []
    for (container_id, location, day), variable in collect.items():
        objective_terms.append(costs["collection_by_location"][location] * variable)
        if location == external:
            objective_terms.append(costs["external_offload_per_container"] * variable)

    for container_id, container in remaining_containers.items():
        free_storage_end = container["arrival_day"] + container["free_storage_days"] - 1
        for day in days:
            if day <= free_storage_end or day < container["arrival_day"]:
                continue
            collected_by_day = pulp.lpSum(
                variable
                for (candidate, _location, collect_day), variable in collect.items()
                if candidate == container_id and collect_day <= day
            )
            objective_terms.append(
                costs["terminal_storage_per_container_day"] * (1 - collected_by_day)
            )

    for (sku, location, day), variable in inventory.items():
        holding_rate = (
            costs["external_holding_per_cbm_day"]
            if location == external
            else costs["local_holding_per_cbm_day"]
        )
        objective_terms.append(
            holding_rate * case["skus"][sku]["unit_volume_cbm"] * variable
        )

    for (sku, origin, _destination, _day), variable in move.items():
        movement_rate = (
            costs["external_retrieval_per_cbm"]
            if origin == external
            else costs["internal_transfer_per_cbm"]
        )
        objective_terms.append(
            movement_rate * case["skus"][sku]["unit_volume_cbm"] * variable
        )

    objective_terms.extend(
        costs["backlog_per_unit_day"] * variable for variable in backlog.values()
    )
    problem += pulp.lpSum(objective_terms)

    start = time.perf_counter()
    status = problem.solve(pulp.PULP_CBC_CMD(msg=solver_message))
    solve_seconds = time.perf_counter() - start
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(
            f"Optimisation failed on day {current_day}: {pulp.LpStatus[status]}"
        )

    collections_today = {
        container_id: location
        for (container_id, location, day), variable in collect.items()
        if day == current_day and _value(variable) > 0.5
    }
    collected_after_today = state.collected_containers | set(collections_today)

    next_inventory = {
        (sku, location): _value(inventory[(sku, location, current_day)])
        for sku in skus
        for location in locations
    }
    next_backlog = {
        (sku, node): _value(backlog[(sku, node, current_day)])
        for sku in skus
        for node in internal
    }
    next_state = SimulationState(next_inventory, next_backlog, collected_after_today)

    components = {
        "collection": sum(
            costs["collection_by_location"][location]
            for location in collections_today.values()
        ),
        "terminal_storage": sum(
            costs["terminal_storage_per_container_day"]
            for container_id, container in case["containers"].items()
            if container_id not in collected_after_today
            and container["arrival_day"] <= current_day
            and current_day
            > container["arrival_day"] + container["free_storage_days"] - 1
        ),
        "local_holding": sum(
            costs["local_holding_per_cbm_day"]
            * case["skus"][sku]["unit_volume_cbm"]
            * next_inventory[(sku, location)]
            for sku in skus
            for location in internal
        ),
        "external_holding": sum(
            costs["external_holding_per_cbm_day"]
            * case["skus"][sku]["unit_volume_cbm"]
            * next_inventory[(sku, external)]
            for sku in skus
        ),
        "external_offloading": sum(
            costs["external_offload_per_container"]
            for location in collections_today.values()
            if location == external
        ),
        "external_retrieval": sum(
            costs["external_retrieval_per_cbm"]
            * case["skus"][sku]["unit_volume_cbm"]
            * _value(variable)
            for (sku, origin, _destination, day), variable in move.items()
            if origin == external and day == current_day
        ),
        "internal_transfer": sum(
            costs["internal_transfer_per_cbm"]
            * case["skus"][sku]["unit_volume_cbm"]
            * _value(variable)
            for (sku, origin, _destination, day), variable in move.items()
            if origin in internal and day == current_day
        ),
        "backlog": costs["backlog_per_unit_day"] * sum(next_backlog.values()),
    }
    components["total"] = sum(components.values())

    day_result = {
        "day": current_day,
        "collections": ", ".join(
            f"{container_id}->{location}"
            for container_id, location in sorted(collections_today.items())
        ),
        "backlog_units": sum(next_backlog.values()),
        "solve_seconds": solve_seconds,
        **components,
    }
    return next_state, day_result, solve_seconds


def run_simulation(
    case: Mapping,
    horizon_days: int,
    solver_message: bool = False,
) -> Tuple[dict, List[dict]]:
    """Run the day-by-day policy over the complete synthetic test period."""

    inventory = {
        (sku, location): case["initial_inventory"].get((sku, location), 0.0)
        for sku in case["skus"]
        for location in case["locations"]
    }
    backlog = {
        (sku, node): 0.0
        for sku in case["skus"]
        for node in case["internal_locations"]
    }
    state = SimulationState(inventory, backlog, set())

    daily_results = []
    for day in range(1, case["config"]["planning_days"] + 1):
        state, day_result, _solve_seconds = solve_horizon(
            case,
            state,
            current_day=day,
            horizon_days=horizon_days,
            solver_message=solver_message,
        )
        daily_results.append(day_result)

    component_names = [
        "collection",
        "terminal_storage",
        "local_holding",
        "external_holding",
        "external_offloading",
        "external_retrieval",
        "internal_transfer",
        "backlog",
    ]
    summary = {
        component: sum(row[component] for row in daily_results)
        for component in component_names
    }
    summary["total"] = sum(summary.values())
    summary["solve_seconds"] = sum(row["solve_seconds"] for row in daily_results)
    summary["ending_backlog_units"] = daily_results[-1]["backlog_units"]
    summary["containers_collected"] = len(state.collected_containers)
    return summary, daily_results
