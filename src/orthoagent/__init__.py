"""orthoagent: domain-specific AI agents for human bones.

Layers (imports only point downward; enforced by tests/test_architecture.py):

    cli            entry point, wires everything
    evals          scores agents and models against ground truth
    agent          LLM loop, backends, report contract, grounding gate
    tools          deterministic tools the agent may call (geometry, case access, predictors)
    train          generic trainer (AMP, grad accumulation, DDP, resumable)
    models         network definitions
    data           dataset generators/adapters
    core           config, run ids, checkpoints, RNG, metrics, stores

See docs/ARCHITECTURE.md.
"""

__version__ = "0.1.0"
