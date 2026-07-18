# Rolling-Horizon Multi-Node Inventory Optimisation

This repository accompanies an industry application developed by the Department
of Industrial Engineering and Decision Analytics (IEDA) at The Hong Kong
University of Science and Technology (HKUST). The work forms part of Theme-based
Research Scheme Project T32-615/24-R. It demonstrates how Operations Research
can translate a concrete enterprise logistics problem into a reproducible
decision model.

## Project and industry partner

[The Hong Kong and China Gas Company Limited (Towngas)](https://www.towngas.com/en/About-Us)
was founded in 1862. It is Hong Kong's first public utility and one of the
largest energy suppliers in Hong Kong. The company provides energy solutions to
homes and businesses. Its Hong Kong services include gas production and
distribution, gas and appliance sales, and after-sales services.

Delivering these services also requires a reliable supply of pipes, water
heaters, appliances, and installation materials. These items support household
services and large projects. The associated material flows create a substantial
inventory and logistics planning requirement alongside Towngas's core gas
operations.

Through repeated discussions with Towngas, the HKUST team identified a specific
planning challenge. Inbound containers carry multiple SKUs, while local storage
space and daily receiving capacity are limited. The cargo terminal offers a
free-storage period that can act as an upstream inventory buffer. The idea is
operationally sound, but its daily implementation requires more than manual
adjustment. Container release, inventory placement, confirmed orders, random
demand, and future capacity must be coordinated across time.

The research contribution is a multi-period optimisation method that jointly
decides when inventory should enter the local network and where it should be
positioned. The algorithm was developed and tested using Towngas operational
data. A preliminary decision-support application was also prepared for company
review and testing.

## Public repository scope

The public implementation retains the general research method. It represents an
upstream cargo terminal, two anonymous internal warehouses, and an optional paid
external-storage node. Every input in this repository is synthetic. No Towngas
operational data, location names, contractual rates, capacity figures, internal
parameters, or production code are included. The numerical results are
illustrative and must not be interpreted as realised industry savings.

## Industry problem and research motivation

A planner must decide when each multi-SKU container should leave the cargo
terminal and where its contents should be positioned. The decision should use
the terminal's free-storage period without creating excessive pressure at the
internal warehouses. It must also satisfy confirmed orders and respond to
random daily demand under storage, receiving, and transfer-capacity limits.

A short-sighted policy can postpone collection because the terminal is free
today. It may then encounter a future demand peak that exceeds daily receiving
capacity. The rolling-horizon method coordinates today's actions with the
confirmed order book over several future days.

## Method

Each day, the code solves a mixed-integer linear optimisation model over a
configurable planning horizon. The model jointly determines:

- the collection day and destination of each multi-SKU container
- inventory held at each location by SKU and day
- transfers between internal warehouses
- retrievals from paid external storage
- demand fulfilment and any carried backlog

The objective minimises container collection, terminal overstay, local and
external holding, external handling, transfer, and backlog costs. Constraints
enforce SKU-level inventory balance, container availability, one-time
collection, collection deadlines, storage limits, and daily receiving and
transfer capacities.

Only the first day's decisions are implemented. The state is then updated with
that day's realised random demand, the horizon moves forward by one day, and the
model is solved again. This receding-horizon structure combines forward planning
with daily operational updates.

## Repository structure

```text
data/synthetic/               Fully synthetic CSV and JSON inputs
src/model.py                  Model construction and rolling simulation
src/run_demo.py               Reproducible experiment and figure generation
tests/test_model.py           Basic behavioural and reproducibility tests
results/                      Generated summary tables and example figure
```

## How to run

Python 3.10 or later is recommended. PuLP uses its bundled open-source CBC
solver, so a commercial solver licence is not required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.run_demo
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The command compares a one-day planning policy with a five-day rolling horizon.
It writes:

- `results/example_summary.csv`
- `results/example_daily_results.csv`
- `results/example_cost_comparison.png`

Run the automated checks with:

```bash
python -m unittest discover -s tests -v
```

## Synthetic example result

![Synthetic policy comparison](results/example_cost_comparison.png)

The figure is generated exclusively from the small public example dataset. Its
purpose is to demonstrate the mechanism and reproducibility of the algorithm,
not to disclose or estimate any partner's operating performance.

In this deliberately capacity-stressed example, the five-day rolling horizon
reduces the total synthetic cost from 138.88 to 44.80 cost units, a 67.7% reduction
relative to one-day planning. The difference comes from anticipating the day-5
demand peak and spreading container receipts across two days. These values are
properties of the synthetic test case only.

## Adapting the example

The files under `data/synthetic/` define the network, SKU volumes, initial
inventory, multi-SKU container contents, confirmed demand, and the forecast and
realised components of random demand. Replace them only with data that you have
permission to use. Keep commercially sensitive inputs outside a public fork.

## Acknowledgement

This work was supported by the Hong Kong RGC Theme-based Research Scheme (T32-615/24-R).

## Licence

The public demonstration code is released under the MIT License.
