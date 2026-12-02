"""Build arm bundles from ./bundle into an output dir and validate/compile them locally.

python tools/build_arms.py <out_dir> [--winner t0|t768] [--validate]
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / 'bundle'
TOOLS6 = ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch']


def agent_yaml(sampling, prompt='prompts/system.md', skills=False):
    y = ['name: swe_agent', 'model: gemma-4-e4b-it-qat-w4a16-ct', f'instruction: !include {prompt}', 'tools:']
    y += [f'  - {t}' for t in TOOLS6]
    if skills:
        y += ['skills:', '  - skills/swe-kit']
    y += [f'generate_content_config: !include configs/{sampling}.yaml']
    return '\n'.join(y) + '\n'


def build(out, name, sampling, skills=False, prompt='system.md', eval_cfg=None):
    d = Path(out) / name
    shutil.rmtree(d, ignore_errors=True)
    (d / 'prompts').mkdir(parents=True)
    (d / 'configs').mkdir()
    if eval_cfg:
        (d / 'eval_config.yaml').write_text('evaluation:\n' + ''.join(f'  {k}: {v}\n' for k, v in eval_cfg.items()))
    else:
        shutil.copy(B / 'eval_config.yaml', d / 'eval_config.yaml')
    shutil.copy(B / 'configs' / f'{sampling}.yaml', d / 'configs' / f'{sampling}.yaml')
    if skills:
        shutil.copy(B / 'prompts' / 'system_skills.md', d / 'prompts' / 'system.md')
        shutil.copytree(B / 'skills', d / 'skills', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    else:
        shutil.copy(B / 'prompts' / prompt, d / 'prompts' / 'system.md')
    (d / 'agent.yaml').write_text(agent_yaml(sampling, skills=skills))
    return d


def build_flat_gate(out, name, sampling, prompt, eval_cfg):
    """flat single agent (6 tools incl. submit_patch) + the review-gate skill from levers/rescue_v1"""
    d = build(out, name, sampling, prompt=prompt, eval_cfg=eval_cfg)
    shutil.copytree(ROOT / 'levers/rescue_v1/skills/review-gate', d / 'skills' / 'review-gate',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    y = (d / 'agent.yaml').read_text().replace('generate_content_config:', 'skills:\n  - skills/review-gate\ngenerate_content_config:')
    (d / 'agent.yaml').write_text(y)
    return d


def build_rescue(out, name, sampling, lever='rescue'):
    d = Path(out) / name
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(ROOT / 'levers' / lever, d, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy(B / 'configs' / f'{sampling}.yaml', d / 'configs' / 'sampling.yaml')
    return d


def validate(d):
    from adk_submission import validate_directory
    from adk_submission.discovery import discover_declared_models
    from swegemma.config import build_submission_limits
    from adk_submission import compile_submission
    from adk_submission.registry import ToolRegistry, ModelRegistry
    limits, gen = build_submission_limits()
    validate_directory(d, limits=limits)
    models = discover_declared_models(d)
    assert models == {'gemma-4-e4b-it-qat-w4a16-ct'} or list(models) == ['gemma-4-e4b-it-qat-w4a16-ct'], models

    def mk(n):
        def f(**kw):
            return '{}'
        f.__name__ = n
        f.__doc__ = n
        return f
    tr = ToolRegistry()
    for t in TOOLS6:
        tr.register(t, mk(t))
    mr = ModelRegistry()
    mr.register('gemma-4-e4b-it-qat-w4a16-ct', 'openai/gemma-4-e4b-it-qat-w4a16-ct')
    agent = compile_submission(submission_dir=d, tool_registry=tr, model_registry=mr, limits=limits,
                               generation_constraints=gen)
    subs = getattr(agent, 'sub_agents', None) or [agent]
    desc = [(a.name, [getattr(t, 'name', None) or getattr(t, '__name__', type(t).__name__) for t in a.tools],
             a.generate_content_config.thinking_config.thinking_budget) for a in subs]
    print(f'{d.name}: valid+compiled {type(agent).__name__} {desc}')


if __name__ == '__main__':
    out = sys.argv[1]
    winner = 't0'
    if '--winner' in sys.argv:
        winner = sys.argv[sys.argv.index('--winner') + 1]
    arms = [build(out, 'A_t0', 'sampling_t0'), build(out, 'B_t768', 'sampling_t768'),
            build(out, 'C_skills_t0', 'sampling_t0', skills=True),
            build(out, 'C_skills_t768', 'sampling_t768', skills=True),
            build_rescue(out, 'R_rescue_t0', 'sampling_t0'), build_rescue(out, 'R_rescue_t768', 'sampling_t768'),
            build_rescue(out, 'R_loc_rescue_t0', 'sampling_t0', lever='loc_rescue'),
            build_rescue(out, 'R_3stage_t0', 'sampling_t0', lever='three_stage'),
            # Run 4 arms
            build_rescue(out, 'R_rescue_v1', 'sampling_t0', lever='rescue_v1'),
            build_rescue(out, 'R_rescue_greedy', 'sampling_greedy', lever='rescue_v1'),
            build(out, 'Base_min_greedy', 'sampling_greedy', prompt='system_organizer.md',
                  eval_cfg={'timeout_seconds': 240, 'max_tool_calls': 28, 'max_time_minutes': 7.5, 'max_turns': 90}),
            # Run 5 candidates
            build(out, 'Base_min_t0', 'sampling_t0', prompt='system_organizer.md',
                  eval_cfg={'timeout_seconds': 240, 'max_tool_calls': 28, 'max_time_minutes': 7.5, 'max_turns': 90}),
            build_rescue(out, 'Base_min_rescue_greedy', 'sampling_greedy', lever='base_rescue'),
            build_rescue(out, 'Base_min_rescue_t0', 'sampling_t0', lever='base_rescue'),
            # Run 6 candidate
            build_flat_gate(out, 'Base_min_gate_greedy', 'sampling_greedy', 'system_organizer_gate.md',
                            {'timeout_seconds': 240, 'max_tool_calls': 28, 'max_time_minutes': 7.5, 'max_turns': 90})]
    if '--validate' in sys.argv:
        for a in arms:
            validate(a)
