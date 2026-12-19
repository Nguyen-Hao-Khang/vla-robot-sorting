# Architecture decision records

Each record captures one technical decision with lasting effect: context, options, decision, consequences. When a decision changes, the team writes a new record and marks the old one "Superseded by ADR xxxx". Accepted records are not edited otherwise.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-simulation-environment.md) | RoboTwin with the Panthera-HT model as the simulator | Accepted |
| [0002](0002-end-to-end-vla.md) | An end-to-end VLA as the main system | Superseded in part by ADR 0006 |
| [0003](0003-data-sources.md) | Training data from a simulated expert and a language model | Accepted |
| [0004](0004-safety-layer.md) | A mandatory safety layer between the policy and the real arm | Accepted |
| [0005](0005-vla-model-selection.md) | Base VLA model | Proposed |
| [0006](0006-modular-vla-architecture.md) | Modular sorting pipeline with frozen SmolVLA encoder | Accepted |

New records copy the structure of an existing one: Context, Options, Decision, Consequences.
