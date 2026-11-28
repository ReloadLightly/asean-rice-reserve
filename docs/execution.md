# Execution record

The first end-to-end experiment was executed in the existing WSL checkout on
28 November 2026. The starting tree was clean, `origin` was
`https://github.com/ReloadLightly/asean-rice-reserve.git`, branch `main`, and the
base commit was `62094cd6c1cac07c5fc1a2f6b40a18de86ddedd0`. No additional repository
instructions or unrelated changes were present.

## Engineering and verification order

1. Read the README sources and distinguish real institutional rules and earmarks
   from synthetic economic inputs. Fix the protocol before final evaluation.
2. Build the environment and test conservation, binding settlement, third-party
   exclusion, timing, observations and two exact backward-induction cases.
3. Run an initial 8-update, 32-season-per-update engineering pass in both treatments.
   Exercise training, saving/loading, validation and held-out evaluation.
4. Profile simulator overhead. Cache stage masks and public observation templates,
   without changing transitions or rewards. Compare observations, actions, events
   and metrics byte-for-byte over 200 seeded random episodes. Fourteen environment
   tests and four learner tests pass, including exact uninterrupted/resumed training.
5. Repeat the engineering run on frozen code as `results/engineering_final`.
   Its policy parameter fingerprints and metrics exactly match the initial run.
   The initial artifacts remain locally in ignored `artifacts/engineering_initial`;
   they are not the published research result. The final engineering verifier
   reproduces all 192 evaluation rows and 320 validation candidate/scenario rows,
   both complete traces and all summary/uncertainty calculations.
6. Execute the fixed main budget: seeds 0–4, both treatments, 400 updates × 128
   complete seasons per run. All ten runs completed, totaling 512,000 seasons and
   4,000 PPO updates. Sum of recorded training-body elapsed times: **968.14 seconds**
   (16.14 minutes), excluding interpreter/startup, tests, evaluation and plotting.
   Training ran sequentially in one process, using one PyTorch CPU thread. The
   installed PyTorch build was 2.7.1+cu126, but no CUDA device or GPU operation was
   used. CPU-only wheels are sufficient for reproduction.
7. Freeze final policies and evaluate the separate held-out panel, then regenerate
   scientific figures and independently replay the complete panel with a different
   inference batching layout. See `results/main/verification.json` for final counts,
   timing and hashes. Final evaluation took 121.96 seconds; independent verification
   took 247.99 seconds and reproduced all 14,336 held-out records, 2,560 validation
   candidate/scenario records and both complete traces. The full unit suite has
   **38 passing tests**. A separate controlled decision replay verifies that
   declining Indonesia's redundant final spot purchases in the selected episode
   reduces regional unmet demand from 4 to 1 kt, with all other actions fixed.

## Runtime and infrastructure notes

The local Python 3.10.12 installation already supplied PyTorch and SciPy. A local
`.venv310` with access to existing site packages added the pinned PettingZoo,
Gymnasium, NumPy, Matplotlib and pytest dependencies. An unused preliminary Python
3.13 environment was excluded from git. All computation stayed local. No paid API,
LLM inference service, remote training job or model credential was used by the
experiment. Codex supplied implementation and review through the existing workflow.

Direct WSL HTTPS connections to GitHub initially stalled during TLS negotiation.
A per-connection TCP maximum segment size of 1,200 bytes restored connectivity.
The publication workaround was confined to the git process and a temporary library
under `/tmp`; no WSL network setting, repository transport, or global git setting
was changed. The existing git credential was used without printing it. A missing
GitHub About description was populated with the research question.

The larger run encountered no resource limit and required no reduced budget or
interrupted-run recovery. Resumption was tested separately and remains available.
The README gives exact full-run and resume commands. Checkpoint metadata and source
hashes identify the actual executed implementation even though the base git commit
predates the new files. Verification logs are kept outside result directories so
hashing does not include a log that changes during verification.
