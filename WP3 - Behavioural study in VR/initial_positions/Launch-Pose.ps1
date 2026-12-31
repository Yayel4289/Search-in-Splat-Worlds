param(
    [Parameter(Mandatory)][ValidateSet('layoutA', 'layoutB')][string]$Layout,
    [Parameter(Mandatory)][ValidateSet('TP', 'TA')][string]$Condition,
    [Parameter(Mandatory)][ValidateRange(1, 5)][int]$Pose,
    [ValidateRange(1, 8)][int]$Downscale = 2,
    [ValidateSet('auto', 'htc', 'ext', 'fb', 'none')][string]$EyeTracking = 'none',
    [string]$TraceDirectory,
    [string]$ControlDirectory,
    [string]$Workspace
)

$ErrorActionPreference = 'Stop'
if (-not $Workspace) { $Workspace = Join-Path $PSScriptRoot '..\..\..\..' }
$Workspace = (Resolve-Path -LiteralPath $Workspace).Path
$id = '{0}-{1}-{2:00}' -f $Layout, $Condition, $Pose
$scene = Join-Path $Workspace "WP1\outputs\3DGS outputs\v2\$Layout\$Condition"
$spawn = Join-Path $PSScriptRoot "poses\$Layout\$Condition\$id.json"
$launcher = Join-Path $Workspace 'WP3\EyeNavGS_Software\scripts\windows\record_vive_pro_eye.ps1'
$parameters = @{
    Scene = $scene
    SpawnFile = $spawn
    Participant = "trial-$id"
    Iteration = '30000'
    Downscale = $Downscale
    EyeTracking = $EyeTracking
}
if ($EyeTracking -ne 'htc' -and $EyeTracking -ne 'auto') { $parameters.SkipSRanipal = $true }
if ($TraceDirectory) { $parameters.OutDir = $TraceDirectory }
if ($ControlDirectory) { $parameters.TrialControlDir = $ControlDirectory }
& $launcher @parameters
