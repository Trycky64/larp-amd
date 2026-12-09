# Optimization plan

1. Map architecture and hot-path candidates; document module boundaries and coverage gaps.
2. Review resource lifetime, memory allocation, synchronization, rendering and shader translation. Check existing upstream fixes before suggesting work.
3. Review loader, HLE, game integration and remaining modules. Establish a reproducible profiling/benchmark protocol using existing diagnostics and Tracy features.
4. Prioritize measured bottlenecks. Apply one minimal, testable improvement per reviewed code mission; compare correctness and performance against the baseline. Do not optimize from static guesses alone.

The initial analysis queue is `.agents/analysis-plan.json`. Each mission has a fresh independent review. The queue stops on failure or unapproved work. It does not automatically implement speculative optimizations or run the game.
