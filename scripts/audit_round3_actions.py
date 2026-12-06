"""Audit action coverage from frozen partition manifests, without training or scoring."""
import json
import pathlib

ROOT=pathlib.Path(__file__).resolve().parents[1]


def main():
    src=ROOT/'data/gpu_round2_expanded/manifest.json';info=json.loads(src.read_text())
    classes=info['decision_classes'];counts={name:part['decisions'] for name,part in info['counts'].items()}
    held=counts['test_kk'];supported=[name for name in classes if held.get(name,0)>0]
    missing=[name for name in classes if not held.get(name,0)]
    output=ROOT/'data/experiments/round3_2026-11-30/action_coverage.json'
    report=dict(status='Coverage audit of source-derived labels; no new action-policy or diffusion result',schema_classes=classes,partition_counts=counts,
                historical_kk_supported=supported,historical_kk_missing=missing,
                limitations=['Only five action categories have historical reference support; ignore has one example.','No independent reviewers are currently available; reviewed expansion is pending.','An action label predicts source annotation; no action is executed.'],
                next_protocol=dict(review='Collect independent human action labels with explicit intent/authorization context for missing and rare categories. Keep CANNOT_DETERMINE for unresolved cases.',
                    comparison='Use matched text features and seeds 0,1,42 for MLP and diffusion. Freeze all hyperparameters/sampling settings using development only.',
                    report='Fixed-schema macro-F1 and supported-class macro-F1 separately, plus per-class support, attack errors where applicable and actual sampling cost.'))
    output.write_text(json.dumps(report,indent=2));print('Historical action coverage:',len(supported),'/',len(classes),'missing:',len(missing))


if __name__=='__main__':main()
