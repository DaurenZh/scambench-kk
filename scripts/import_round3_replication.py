"""CPU-only, immutable import of all returned Round 3 seed-replication records.

Validates the delivered sidecar, frozen parent, development scores and all-seed
statistics. Does not load weights, execute CUDA, or open training/test corpora.
"""
import argparse
import csv
import json
import pathlib
import re
import statistics

import audit_round3_precision as audit
from import_round3_precision import strict_score_rows, assert_equal, require_hash, sha_bytes
from import_round3_results import verify_run
from train_transformer import development_metrics

ROOT = pathlib.Path(__file__).resolve().parents[1]
SIDECAR = 'ROUND3_REPLICATION_PLAN.json'
SIDECAR_SHA = '866b9defbe80f4ec798863646c7b5c4e8c6ecf835247106208b29bc5d7ce3999'
TOOLS_LEDGER_SHA = '752d798d85aa7b4ee5f935d1fa5870e2092490e356e3aa3dc25844790017e7d5'
DELIVERED_HELPER_SHA = '5ccca2c72d21787efd3c97d95c3e40a97dc2828c82ae88b39fa7286de5f0ae4b'
RUNS = ['replicate_base_s0', 'replicate_en_plus_s0', 'replicate_base_s1', 'replicate_en_plus_s1']
RAW = ['run.json', 'training_summary.json', 'training_resources.json', 'validation_metrics.json', 'training_log.json', 'console.log']
METRICS = [prefix + metric for prefix in ['', 'en_', 'kk_'] for metric in audit.METRIC_NAMES]
LIMITS = [
    'The two-arm seed stage followed a four-way development screen and precision audit; this is exploratory development analysis, not a fresh independent confirmation.',
    'Three retained seeds per arm provide descriptive means/sample SD, not confidence intervals. No winning seed is selected or discarded.',
    'BF16 aggregate reproduction does not establish original Trainer per-item identity, because original Trainer per-item predictions are unavailable.',
    'Silver Kazakh labels/meaning remain incompletely reviewed; independent fresh evaluation is pending.',
    'Model weights and checkpoint optimizer/RNG/state files remain on Windows; fingerprints and resume metadata are recorded, not independently replayed.',
    'A resumed run has final-segment timing/peak memory only; its total-run time and fresh-run numerical equivalence are not established.',
    'Delivered helper bytes are verified, but the executed Windows replication-helper SHA was not recorded in returns. The c9ed88 training-runner fingerprint is recorded and verified.',
    'No returned result ZIP was supplied or verified; the importer verifies extracted JSON/log files and preserves their bytes.',
    'Local training/test corpora are not opened. Training-file fingerprints are checked against the pinned sidecar, manifest and checksum ledger.',
    'Reported BF16 autocast is retained for comparison; native BF16 support remains false and no native hardware-speed claim is made.',
]


def parse(data):return json.loads(data.decode('utf-8-sig'))


def expected_files():
    values = {SIDECAR, 'parent_plan.json', 'seed42_precision_audit_reference.json', 'summary.json'}
    values |= {run + '/' + name for run in RUNS for name in RAW + ['EXPORT_MANIFEST.json', 'dev_scores_fp32.json', 'dev_scores_bf16.json']}
    values |= {'seed42/data_' + dataset + '_s42/' + name for dataset in ['base', 'en_plus'] for name in ['run.json', 'training_summary.json', 'validation_metrics.json']}
    return values


def returned_files(source):
    source = pathlib.Path(source).resolve()
    if not source.is_dir():raise ValueError('Supply the extracted replication-results directory; no ZIP import is implied')
    files = {}
    for path in source.rglob('*'):
        if path.is_symlink():raise ValueError('Returned symlinks are not allowed')
        if not path.is_file() or path.name == '.DS_Store':continue
        name = path.relative_to(source).as_posix()
        if name not in expected_files():raise ValueError('Unexpected file; only compact development JSON/log records are allowed: ' + name)
        if path.stat().st_size > 5_000_000:raise ValueError('Unexpectedly large result record')
        files[name] = path
    if set(files) != expected_files():raise ValueError('Complete two-arm, three-seed return requires exactly 46 result files')
    return {name: path.read_bytes() for name, path in files.items()}


def verify_trust(files, bundle, tools, precision):
    bundle = pathlib.Path(bundle); tools = pathlib.Path(tools); precision = pathlib.Path(precision)
    if sha_bytes(files[SIDECAR]) != SIDECAR_SHA:raise ValueError('Returned replication sidecar fingerprint differs')
    if files[SIDECAR] != (tools/SIDECAR).read_bytes():raise ValueError('Returned sidecar differs from delivered tools')
    ledger = tools/'round3_replication_tools_checksums.json'
    if audit.sha(ledger) != TOOLS_LEDGER_SHA:raise ValueError('Delivered tool checksum ledger differs')
    checks = audit.load(ledger)
    for name, digest in checks.items():
        if name not in [SIDECAR, 'ROUND3_REPLICATION_START.txt', 'replicate_round3.py', '18_round3_seed_replication.ipynb']:
            raise ValueError('Unexpected delivered tool path')
        if audit.sha(tools/name) != digest:raise ValueError('Delivered replication tool differs: ' + name)
    if audit.sha(tools/'replicate_round3.py') != DELIVERED_HELPER_SHA:raise ValueError('Delivered replication helper differs')
    parent, datasets, fingerprints = audit.verify_sources(bundle)
    if files['parent_plan.json'] != (bundle/'plan.json').read_bytes():raise ValueError('Returned parent plan differs')
    sidecar = parse(files[SIDECAR]); old = audit.load(precision/'comparison.json')
    if files['seed42_precision_audit_reference.json'] != (precision/'comparison.json').read_bytes():raise ValueError('Returned seed42 precision reference differs')
    if (sidecar.get('schema') != 'round3-seed-replication-v1' or sidecar.get('parent_plan_sha256') != audit.FROZEN_PLAN_SHA
        or sidecar.get('parent_checksum_ledger_sha256') != audit.FROZEN_CHECKSUMS_SHA or sidecar.get('frozen_sources') != audit.FROZEN_SOURCES):
        raise ValueError('Sidecar parent/source controls differ')
    if sha_bytes(files['seed42_precision_audit_reference.json']) != sidecar['precision_audit']['sha256'] or old.get('status') != 'COMPLETED_BF16_AGGREGATES_MATCH_LOGS':
        raise ValueError('A passed matching-precision reference is required')
    if [r.get('id') for r in sidecar.get('runs', [])] != RUNS or sidecar.get('expected_seeds') != [42, 0, 1]:
        raise ValueError('Sidecar run/seed coverage differs')
    frozen = audit.load(bundle/'checksums.json')
    for name, digest in sidecar['dataset_sha256'].items():
        if name not in {'datasets/'+d+'/'+n for d in ['base','en_plus'] for n in ['manifest.json','train_en.jsonl','train_silver.jsonl','dev_en.jsonl','dev_silver.jsonl']}:
            raise ValueError('Unexpected sidecar data path')
        if frozen.get(name) != digest:raise ValueError('Sidecar dataset fingerprint differs from frozen ledger')
        if name.endswith('manifest.json') or '/dev_' in name:
            if audit.sha(bundle/name) != digest:raise ValueError('Development/manifest bytes differ')
    return sidecar, parent, datasets, fingerprints, old


def validate_resume(run, resource, runid):
    resume = run.get('resume')
    if type(resource.get('resumed_segment')) is not bool or resource['resumed_segment'] is not bool(resume):
        raise ValueError('Resume metadata and resource segment disagree')
    if resume is None:return None
    if not isinstance(resume, str):raise ValueError('Malformed resume checkpoint')
    normalized = resume.replace('\\', '/'); parts = normalized.split('/')
    if '..' in parts or len(parts) < 3 or parts[-3:-1] != ['round3_results', runid]:
        raise ValueError('Resume checkpoint belongs to a foreign/smoke run')
    match = re.fullmatch(r'checkpoint-([1-9][0-9]*)', parts[-1])
    if not match or not 0 < int(match.group(1)) < 1000:raise ValueError('Invalid recovery checkpoint update')
    return dict(checkpoint=parts[-1], metadata_only=True, optimizer_rng_state_locally_verified=False,
                fresh_run_numerical_equivalence_established=False)


def verify_exports(payloads, metadata, run, summary, rows, raw_hashes, environment, sidecar_sha):
    if metadata.get('schema') != 'round3-seed-development-exports-v1' or metadata.get('sidecar_sha256') != sidecar_sha:
        raise ValueError('Wrong development export schema/sidecar')
    if metadata.get('manifest_sha256') != run['manifest_sha256'] or metadata.get('best_model_checkpoint') != summary['best_model_checkpoint']:
        raise ValueError('Export dataset/checkpoint identity differs')
    require_hash(metadata.get('model_weights_sha256'), 'reported model weights')
    for key in ['torch','cuda_runtime','gpu','compute_capability','default_bf16_query','native_bf16','matmul_allow_tf32','cudnn_allow_tf32','packages']:
        if metadata.get('environment', {}).get(key) != environment.get(key):raise ValueError('Export CUDA/package environment differs: ' + key)
    if metadata['environment'].get('native_bf16') is not False or metadata['environment'].get('default_bf16_query') is not True:
        raise ValueError('Unexpected native BF16 capability claim')
    if set(metadata.get('source_sha256', {})) != set(raw_hashes):raise ValueError('Unexpected raw-source hash inventory')
    for name, digest in raw_hashes.items():
        if metadata['source_sha256'][name] != digest:raise ValueError('Returned source checksum differs: ' + name)
    values = {}
    for mode in ['fp32', 'bf16']:
        export = payloads[mode]; strict_score_rows(export)
        provenance = export.get('precision_provenance', {})
        if (provenance.get('weights_dtype') != 'float32' or provenance.get('forward') != mode
            or provenance.get('bf16_autocast_enabled') is not (mode == 'bf16') or provenance.get('native_bf16') is not False):
            raise ValueError('Explicit forward precision differs')
        if export.get('window_aggregation') != 'mean logits per conversation':raise ValueError('Wrong window aggregation')
        aligned = audit.align_scores(export, rows, run, summary, metadata['model_weights_sha256'])
        values[mode] = development_metrics(aligned['dev_en']+aligned['dev_silver'], rows['dev_en']+rows['dev_silver'], audit.CLASSES)
        assert_equal(values[mode], metadata[mode+'_metrics'], mode+'/export metrics')
    return values


def group_statistics(entries):
    groups = {}
    for dataset in ['base', 'en_plus']:
        chosen = [r for r in entries if r['dataset'] == dataset]
        if len(chosen) != 3 or {r['seed'] for r in chosen} != {42, 0, 1}:raise ValueError('Incomplete or duplicate seed coverage')
        groups[dataset] = {}
        for precision in ['selection_bf16', 'inference_fp32']:
            groups[dataset][precision] = {}
            for metric in METRICS:
                values = [r[precision][metric] for r in chosen]
                if any(type(v) not in [int,float] or not __import__('math').isfinite(v) for v in values):raise ValueError('Nonfinite seed metric')
                groups[dataset][precision][metric] = dict(n=3, mean=statistics.mean(values), sample_sd=statistics.stdev(values))
    return groups


def paired_seed_deltas(entries):
    result = {}
    indexed = {(r['dataset'], r['seed']): r for r in entries}
    for precision in ['selection_bf16', 'inference_fp32']:
        result[precision] = {}
        for metric in METRICS:
            values = [indexed[('en_plus', seed)][precision][metric] - indexed[('base', seed)][precision][metric] for seed in [42, 0, 1]]
            result[precision][metric] = dict(seeds=[42,0,1], differences=values, mean=statistics.mean(values), sample_sd=statistics.stdev(values),
                                           contrast='English additions minus base, paired by seed', scope='Descriptive n=3 differences; no inferential confidence interval')
    return result


def verify_returned(source, bundle, tools, precision):
    files = returned_files(source); sidecar, parent, datasets, fingerprints, passed = verify_trust(files, bundle, tools, precision)
    ledger = parse(files['summary.json'])
    if ledger.get('schema') != 'round3-seed-replication-summary-v1' or ledger.get('sidecar_sha256') != SIDECAR_SHA:
        raise ValueError('Returned summary sidecar/schema differs')
    entries = []; reports = {}; raw_reference_hashes = {}; schedules = {}; per_seed_rows = []
    for dataset in ['base','en_plus']:
        reference = sidecar['seed42'][dataset]; runid = reference['id']; prior = passed['runs'][runid]
        if reference['source_sha256'] != prior['source_sha256'] or reference['model_weights_sha256'] != prior['model_weights_sha256']:
            raise ValueError('Seed42 reference source/weight identity differs')
        for name in ['run.json','training_summary.json','validation_metrics.json']:
            data = files['seed42/'+runid+'/'+name]
            if sha_bytes(data) != reference['source_sha256'][name]:raise ValueError('Returned seed42 metadata differs: '+name)
        run = parse(files['seed42/'+runid+'/run.json']); summary = parse(files['seed42/'+runid+'/training_summary.json']); logged = parse(files['seed42/'+runid+'/validation_metrics.json'])
        if run.get('seed') != 42 or run.get('smoke') is not False or summary.get('global_step') != 1000 or summary.get('completed') is not True:
            raise ValueError('Invalid original seed42 completion metadata')
        entry = dict(id=runid,dataset=dataset,seed=42,status='completed_existing_seed42')
        for mode,key in [('bf16','selection_bf16'),('fp32','inference_fp32')]:
            path = pathlib.Path(precision)/runid/('dev_scores_'+mode+'.json'); export = audit.load(path); strict_score_rows(export)
            if audit.sha(path) != prior['output_sha256'][path.name]:raise ValueError('Previously verified seed42 score file changed')
            aligned = audit.align_scores(export,datasets[dataset],run,summary,reference['model_weights_sha256'])
            m = development_metrics(aligned['dev_en']+aligned['dev_silver'],datasets[dataset]['dev_en']+datasets[dataset]['dev_silver'],audit.CLASSES)
            assert_equal(m,prior[mode+'_metrics'],runid+'/'+mode)
            if mode=='bf16':assert_equal(m,{k.removeprefix('eval_'):v for k,v in logged.items() if k.removeprefix('eval_') in METRICS},runid+'/logged')
            entry[key]=m;raw_reference_hashes[runid+'/'+path.name]=audit.sha(path)
        entries.append(entry)
    for spec in sidecar['runs']:
        runid = spec['id']; dataset = spec['dataset']; raw = {name: parse(files[runid+'/'+name]) for name in RAW if name.endswith('.json')}
        run=raw['run.json']; summary=raw['training_summary.json']; resource=raw['training_resources.json']; logged=raw['validation_metrics.json']
        if type(run.get('seed')) is not int or run['seed']!=spec['seed']:raise ValueError('Run seed must match its frozen integer seed')
        manifest_path=pathlib.Path(bundle)/'datasets'/dataset/'manifest.json'; manifest=audit.load(manifest_path)
        report=verify_run(raw,{k:v for k,v in spec.items() if k!='registered_in_parent_plan'},manifest,audit.sha(manifest_path),audit.FROZEN_SOURCES['train_transformer.py'])
        if audit.suffix(run.get('data'))!=dataset or audit.suffix(run.get('output'))!=runid:raise ValueError('Run path identity differs')
        recovery=validate_resume(run,resource,runid)
        metadata=parse(files[runid+'/EXPORT_MANIFEST.json'])
        if metadata.get('run_id')!=runid:raise ValueError('Development export run ID differs')
        payloads={mode:parse(files[runid+'/dev_scores_'+mode+'.json']) for mode in ['fp32','bf16']}
        if set(metadata.get('output_sha256',{}))!={'dev_scores_fp32.json','dev_scores_bf16.json'}:raise ValueError('Unexpected score-output hash inventory')
        for mode in payloads:
            name='dev_scores_'+mode+'.json'
            if sha_bytes(files[runid+'/'+name])!=metadata['output_sha256'][name]:raise ValueError('Development output checksum differs')
        raw_hashes={name:sha_bytes(files[runid+'/'+name]) for name in RAW if name.endswith('.json')}
        metrics=verify_exports(payloads,metadata,run,summary,datasets[dataset],raw_hashes,sidecar['environment'],SIDECAR_SHA)
        comparison=dict(all_metrics_match_logged=all(abs(metrics['bf16'][key]-logged['eval_'+key])<=1e-10 for key in METRICS), differences={key:metrics['bf16'][key]-logged['eval_'+key] for key in METRICS})
        assert_equal(comparison,metadata.get('bf16_vs_logged'),runid+'/BF16 reproduction')
        if not comparison['all_metrics_match_logged'] or metadata.get('status')!='BF16_AGGREGATES_MATCH_LOGS':raise ValueError('Unresolved BF16 reproduction mismatch')
        entry=dict(id=runid,dataset=dataset,seed=spec['seed'],status='completed',selection_bf16=metrics['bf16'],inference_fp32=metrics['fp32'],inference_bf16=metrics['bf16'],export_status=metadata['status'])
        entries.append(entry);report.update(metrics=metrics,resume=recovery,source_record_sha256=raw_hashes,model_weights_sha256_reported=metadata['model_weights_sha256'],model_weights_locally_verified=False)
        reports[runid]=report
    index={r.get('id'):r for r in ledger.get('runs',[])}
    if len(index)!=len(entries) or len(index)!=len(ledger['runs']) or set(index)!={r['id'] for r in entries}:raise ValueError('Summary seed/run inventory differs')
    for entry in entries:
        claimed=index[entry['id']]
        for key,value in entry.items():assert_equal(value,claimed.get(key),entry['id']+'/summary/'+key)
    groups=group_statistics(entries)
    if set(ledger.get('groups',{}))!=set(groups):raise ValueError('Summary arm coverage differs')
    for dataset,values in groups.items():
        claimed=ledger['groups'][dataset]
        for precision,result in values.items():assert_equal(result,claimed.get(precision),dataset+'/'+precision+'/all-seed statistics')
        if (claimed.get('expected_seeds')!=[42,0,1] or claimed.get('missing_selection_seeds')!=[] or claimed.get('missing_fp32_seeds')!=[]
            or claimed.get('reproduction_mismatch_run_ids')!=[] or claimed.get('status')!='complete_three_seeds' or claimed.get('verification_status')!='no_returned_precision_mismatch'):
            raise ValueError('Summary missing/mismatch status differs')
    paired=paired_seed_deltas(entries)
    for entry in entries:
        for precision in ['selection_bf16','inference_fp32']:
            for scope,prefix in [('pooled',''),('en','en_'),('silver_kk','kk_')]:
                per_seed_rows.append(dict(run=entry['id'],dataset=entry['dataset'],seed=entry['seed'],precision=precision,scope=scope,**{metric:entry[precision][prefix+metric] for metric in audit.METRIC_NAMES}))
    result=dict(schema='round3-seed-replication-verification-v1',status='All six retained seeds and both numerical modes verified on development only',
                source_file_sha256={name:sha_bytes(data) for name,data in files.items()},source_inventory_files=len(files),
                delivered_helper_sha256=DELIVERED_HELPER_SHA,executed_replication_helper_sha256_recorded=False,
                local_current_replication_helper_sha256=audit.sha(ROOT/'scripts/replicate_round3.py'),
                training_runner_sha256=audit.FROZEN_SOURCES['train_transformer.py'],sidecar_sha256=SIDECAR_SHA,
                bundle_source_sha256=fingerprints,seed42_score_reference_sha256=raw_reference_hashes,
                importer_script_sha256=audit.sha(pathlib.Path(__file__)),seed_order=[42,0,1],entries=entries,new_runs=reports,
                groups=groups,paired_seed_deltas=paired,test_partitions_read=False,training_corpora_read=False,model_weights_read=False,
                archive_verification='Extracted JSON/log directory only; no returned result ZIP supplied or verified',limitations=LIMITS)
    return result,files,per_seed_rows


def import_returned(source,bundle,tools,precision,out):
    out=pathlib.Path(out)
    if out.exists():raise ValueError('Choose a fresh versioned replication-verification directory')
    if any(out.resolve().is_relative_to(pathlib.Path(path).resolve()) for path in [source,bundle,tools,precision]):raise ValueError('Output must be outside frozen/source directories')
    report,files,per_seed=verify_returned(source,bundle,tools,precision)
    out.mkdir(parents=True)
    for name,data in files.items():
        dest=out/'returned'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
    audit.write(out/'verification.json',report)
    rows=[]
    for dataset,scopes in report['groups'].items():
        for precision,metrics in scopes.items():
            for metric,values in metrics.items():rows.append(dict(dataset=dataset,precision=precision,metric=metric,**values))
    for name,values in [('comparison.csv',rows),('per_seed.csv',per_seed)]:
        with (out/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    lines=['ROUND 3 — VERIFIED SEED REPLICATION','',report['status'],
           'All 46 extracted JSON/log records archived byte-for-byte. No returned ZIP verified.',
           'All 18 metrics recomputed in each numerical mode for all six retained fitted runs.',
           'Means and sample SD use seeds 42, 0, 1, retaining every run. These SDs are not confidence intervals.','']
    for dataset,scopes in report['groups'].items():
        for precision,metrics in scopes.items():
            lines.append('%s / %s: pooled F1 %.6f (sample SD %.6f); silver KK F1 %.6f (SD %.6f).'%(dataset,precision,metrics['macro_f1']['mean'],metrics['macro_f1']['sample_sd'],metrics['kk_macro_f1']['mean'],metrics['kk_macro_f1']['sample_sd']))
    lines += ['', 'Paired English-addition minus base differences (same seeds; descriptive n=3):']
    for precision,metrics in report['paired_seed_deltas'].items():
        for metric in ['macro_f1','kk_macro_f1','binary_macro_f1']:
            value=metrics[metric];lines.append('%s / %s: differences %s; mean %+.6f, sample SD %.6f.'%(precision,metric,', '.join('%+.6f'%v for v in value['differences']),value['mean'],value['sample_sd']))
    lines += ['', 'Resume/resources:']
    for runid,result in report['new_runs'].items():
        lines.append('%s: reported final execution segment %.2f min; resumed=%s; allocated %.2f MiB, reserved %.2f MiB. Not a reconstructed full-run total.'%(runid,result['resources']['wall_minutes'],bool(result['resume']),result['resources']['allocated_MiB'],result['resources']['reserved_MiB']))
    lines += ['', 'LIMITATIONS']+['- '+text for text in LIMITS]
    (out/'RESULT_REVIEW.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:12]));print('Saved:',out)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=pathlib.Path)
    p.add_argument('--bundle',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle')
    p.add_argument('--tools',type=pathlib.Path,default=ROOT/'data/round3_replication_tools')
    p.add_argument('--precision',type=pathlib.Path,default=ROOT/'data/experiments/round3_2026-11-30/precision_verified/returned')
    p.add_argument('--out',type=pathlib.Path,default=ROOT/'data/experiments/round3_2026-11-30/replication_verified')
    args=p.parse_args(argv);import_returned(args.source,args.bundle,args.tools,args.precision,args.out)


if __name__=='__main__':main()
