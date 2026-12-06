param(
    [Parameter(Mandatory)]
    [ValidateSet('A', 'B', 'C')]
    [string]$Arm,

    [ValidateSet(640, 3840)]
    [int]$Rollouts = 640,

    [string]$ExperimentRoot = 'F:/scratch/ppo-followup-2026-12-01'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$env:PYTHONPATH = Join-Path $repo 'src'
$env:OMP_NUM_THREADS = '1'
$env:ARMIGO_CALIB_CACHE = 'F:/scratch/calib_cache'

$stage = if ($Rollouts -eq 640) { 'pilot' } else { 'full' }
$runName = "ppo-followup-$stage-$($Arm.ToLowerInvariant())"
$out = Join-Path $ExperimentRoot "$stage-$($Arm.ToLowerInvariant())"
$learningRate = if ($Arm -eq 'A') { '1e-6' } else { '1e-5' }
$klTarget = if ($Arm -eq 'C') { '1.3' } else { '0' }
$checkpoints = if ($Rollouts -eq 640) { '640' } else { '640,1920,3840' }

$trainArgs = @(
    '-u', 'scripts/vla/grpo_act_grasp.py', '--ckpt', 'F:/scratch/grpo/r1/iter-0060',
    '--run-name', $runName, '--out', $out, '--iterations', '600',
    '--episode-budget', "$Rollouts", '--exact-episode-budget', '--episode-checkpoints', $checkpoints,
    '--seed0', '9725001', '--seed-max', '9726999', '--seed', '0',
    '--groups-per-iter', '8', '--group-size', '8', '--workers', '8', '--pool-frac', '0.5',
    '--reward', 'handoff', '--algo', 'ppo', '--precision', 'fp32', '--contact-dr', 'off',
    '--kl-target', $klTarget, '--kl-coef', '0.02', '--kl-coef-init', '0.02', '--kl-stop', '0',
    '--sigma-init', '0.03', '--end-kl-coef', '1.0', '--epochs', '1',
    '--lr', $learningRate, '--backbone-lr', '2e-7', '--seed-value-init',
    '--measure-post-update-kl', '--guard-post-update-kl', '--det-eval-every', '0', '--no-mlflow'
)

Push-Location $repo
try {
    & (Join-Path $repo '.venv/Scripts/python.exe') @trainArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
