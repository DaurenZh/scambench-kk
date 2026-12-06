CURRENT DEFENSE — 6 DECEMBER 2026

ScamBench_KK_Defense_2026-12-06.pptx is the current editable presentation.
Use slides 1–13 for the planned 10-minute defense. Slides 14–19 are technical
backups for questions. The rehearsal budget includes 40 seconds of live UI use;
actual spoken duration needs rehearsal.

Matching speech: reports/defense_2026-12-06/speech.txt
Slide content, timing and exact narration: reports/defense_2026-12-06/slide_script.json
Defense questions: reports/defense_2026-12-06/Q_AND_A.txt
Latest experiment summary: reports/ROUND3_RESULTS_SUMMARY.txt
Previous presentation: docs/archive/ScamBench_KK_10min_pre_round3.pptx

The deck distinguishes the historical 300 EN + 300 KK reference from Round 3's
1,208 EN + 399 silver-KK development comparisons. Review and fresh evaluation
are deferred; the presentation does not claim independent confirmation.

REBUILD
The builder uses the supplied Codex presentation runtime (@oai/artifact-tool
2.8.194), rather than the legacy Python presentation builders. The final PPTX is
editable in PowerPoint without that runtime.

Set these paths from the installed runtime and presentation skill:
  RUNTIME_NODE_MODULES  Directory containing @oai/artifact-tool
  RUNTIME_PYTHON        Supplied Python executable for package/layout validation
  PRESENTATION_SKILL_DIR  Installed presentations skill directory
Run with the supplied Node executable:
  node scripts/build_refined_defense.mjs <new-revision-number>

Rebuilding requires the committed verified evidence and the matching slide_script.
Private source renders, drafts, dependency links and validation receipts stay in
.presentation-build/, which Git ignores. Native tables, charts, diagrams and
speaker notes remain editable. The UI image is a real illustrative TF-IDF screenshot.
