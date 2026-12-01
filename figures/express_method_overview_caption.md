# Suggested paper caption

**Figure X. Overview of implemented EXPRESS-Bench execution branches.** Each run uses one of four online configurations. Fine-EQA uses VLM/TSDF perception and a rule-based GOE/FBE decision. Jev routes over the same feasible candidates using online state (fair) or additional current-field-of-view semantic labels (privileged oracle). Intern-Decision-4B supports three planner evidence inputs (VLM state, current RGB, or visible objects) and a separate RGB direct-action path that bypasses planner candidates. Evidence-aware active perception uses current/key-frame RGB and TSDF geometry to propose reachable FBE frontiers and optional GOE revisits; one structured call scores a verifier and candidate value/cost, and a local utility rule chooses STOP or EXPLORE. Exploration returns to the next Habitat observation. At STOP or budget exhaustion, Qwen-VL generates the answer by default; the legacy Intern branch can optionally use a finite-choice Intern answer. The gold answer enters only during EAC scoring. The active branch has no semantic-sensor input; forced stops make no decision-model call, and navigation places the agent at a bounded PathFinder waypoint.

Suggested LaTeX inclusion:

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/express_method_overview.pdf}
  \caption{Overview of the implemented EXPRESS-Bench execution branches. See the detailed caption above for the fair/oracle and planner/direct distinctions.}
  \label{fig:express-method-overview}
\end{figure*}
```
