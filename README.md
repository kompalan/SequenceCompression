# Sequence Compressor


<!-- > Note: This is a smaller part of a larger project. See [my le-wm fork](https://github.com/kompalan/le-wm) for information on how this all fits together. -->

## Brief Explanation

The recent [*LeWorldModel*](https://arxiv.org/abs/2603.19312) paper trains JEPA-based dynamics models without 
heuristics like stop-gradients or EMA targets, but it flags two important 
[limitations](https://arxiv.org/html/2603.19312v3#S6): **planning horizons stay 
short**, and training data must **densely cover the task's state space**. This repository aims to investigate whether both may 
share one root cause: a lack of "good" interaction data.

### **Short horizons.** 
Each predicted latent is a slightly degraded copy of the 
ground truth. Feed that back in as input, and errors compound. As later 
predictions drift further from reality, the model never fully internalizes 
the dynamics of its environment. Even in simple settings like PushT, performance collapses as the 
goal is pushed further into the future.

### **Poor coverage (or, what makes interaction data "good"?)** 
The fix isn't just more data, but *redundant* data so the model generalizes the 
dynamics instead of memorizing trajectories.

**The idea:** 
Synthesize new training examples from existing interaction data. 
Given 1k episodes of length $M$, don't just train on individual transitions — 
also compress subsequences of each episode and train on those as *compound* 
transitions. This teaches the model not only how one action changes an 
observation, but how a *chain* of actions composes into a single transformation.

This gives two payoffs:
- **More data:** each $M$-step episode expands into its $M^2$ possible subsequences.
- **Hierarchical planning:** the model learns latent "actions" spanning arbitrary 
  numbers of timesteps — a vocabulary for long-horizon planning.

<!-- Here's a little video I made with Claude to better explain what I'm trying to test: -->
<!-- <p align="center"><video src="https://github.com/user-attachments/assets/7b6d8ab6-ae74-472e-9cbd-94f7e21e5192""></video></p> -->

## Related Work

- [ACT](https://arxiv.org/abs/2304.13705): A seminal paper in learning manipulation through demonstration. They also use fixed length chunks rather than planning single actions. This work differs in that we use explicit planning with a learned world-model, and we aim to extend to fixed-length chunks.

- [Accelerating Reinforcement Learning with Learned Skill Priors](https://arxiv.org/abs/2010.11944): The authors try to extract "skills" from prior interaction data and train a network to propose relevant skills based on observations. The authors show that doing this results in much better performance on robotic manipulation in the D4RL kitchen environment.

<!-- - [CompILE](https://arxiv.org/pdf/1812.01483): The authors tr -->
## Architecture

<img width="1477" height="921" alt="Screenshot 2026-12-18 at 12 51 40 AM" src="https://github.com/user-attachments/assets/e6da6596-7123-4145-9d19-846baed39146" />

## Training

The training script is located in `src/sequence_compression/` under `train.py`. To kick off training, simply run:
```
uv run train
```

## Early Results

<figure>
  <img width="2080" height="650" alt="examples_H32_L8" src="https://github.com/user-attachments/assets/77e447b4-8171-4206-a061-1761f9973a2e" />
</figure>

<img width="1245" height="482" alt="cost_trace" src="https://github.com/user-attachments/assets/ae5eca1d-d447-4d83-a496-61b1406bb561" />

Early Results show that the transformer is able to reconstruct sequences, even at long time horizons spanning 32 actions. The figure above shows one such reconstruction for a 2D PushT task compared against other compression methods like PCA and DCT. Using a transformer compresses sequences well, but at the cost of smoothing the trajectory.
