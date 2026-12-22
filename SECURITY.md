# Security

Please do not describe a vulnerability in a public issue. Write to the address on the [project page](https://lemonterminator.github.io/Armigo/#contact), or open an issue that only asks for a private contact.

Only the current `main` branch gets fixes.

## What to keep in mind

- The servers in this repository (catalog, agent, policy and Isaac bridge) are meant for your own machine. They listen on `127.0.0.1` by default and have no user accounts. Do not expose them to a network.
- Load model weights and run folders only from sources you trust. Some detector files are PyTorch checkpoints.
- This is research code for simulation. It has no safety functions for a real robot arm.
