# Extract evaluation results from the saved colab.ipynb outputs into results\results_backup.json.
# Sources: RESULTS_BACKUP lines (complete result files, printed after every evaluate_parallel run) and the
# per-scene lines "[label] k/n  scene S (sample s)  placed P ..." (so even an interrupted run is kept).
# Save the notebook first (Ctrl+S). Restore on a new server: upload the output file as
# /content/results_backup.json and run the "Restore results" cell.
param(
    [string]$Notebook = (Join-Path $PSScriptRoot "..\colab.ipynb"),
    [string]$Out = (Join-Path $PSScriptRoot "..\results\results_backup.json")
)
$nb = Get-Content $Notebook -Raw -Encoding UTF8 | ConvertFrom-Json
$chunks = foreach ($cell in $nb.cells) {
    foreach ($o in $cell.outputs) { if ($o.text) { ($o.text -join "") } }
}
$lines = ($chunks -join "`n") -split "\r?\n|\r"

$data = @{}
function Add-Result($label, $key, $value) {
    if (-not $data.ContainsKey($label)) { $data[$label] = [ordered]@{} }
    if (-not $data[$label].Contains($key)) { $data[$label][$key] = $value }
}

# Complete backups first (latest line wins), then per-scene lines only fill gaps.
$backups = @($lines | Where-Object { $_.StartsWith("RESULTS_BACKUP ") })
if ($backups.Count -gt 1) { [array]::Reverse($backups) }
foreach ($line in $backups) {
    $obj = $line.Substring(15) | ConvertFrom-Json
    foreach ($label in $obj.PSObject.Properties) {
        foreach ($scene in $label.Value.PSObject.Properties) { Add-Result $label.Name $scene.Name $scene.Value }
    }
}
$re = '^\[(?<label>[^\]]+)\] \d+/\d+\s+scene (?<seed>\d+) \(sample (?<ss>\d+)\)\s+placed (?<p>\d+)(\s+grasp (?<g>\d+))?\s+\((?<m>[\d.]+) min'
foreach ($line in $lines) {
    $m = [regex]::Match($line, $re)
    if (-not $m.Success) { continue }
    $key = if ($m.Groups["ss"].Value -eq "0") { $m.Groups["seed"].Value } else { "$($m.Groups['seed'].Value)+$($m.Groups['ss'].Value)" }
    $grasp = if ($m.Groups["g"].Success) { [int]$m.Groups["g"].Value } else { $null }
    Add-Result $m.Groups["label"].Value $key ([ordered]@{
        placed = [int]$m.Groups["p"].Value; grasp = $grasp; minutes = [double]$m.Groups["m"].Value; recovered = $true })
}

New-Item -ItemType Directory -Force (Split-Path $Out) | Out-Null
$json = $data | ConvertTo-Json -Depth 6 -Compress
[IO.File]::WriteAllText((Resolve-Path (Split-Path $Out)).Path + "\" + (Split-Path $Out -Leaf), $json, (New-Object Text.UTF8Encoding $false))
foreach ($label in ($data.Keys | Sort-Object)) {
    $placed = @($data[$label].Values | ForEach-Object { $_.placed })
    $mean = ($placed | Measure-Object -Average).Average
    "{0,-22} {1,3} episodes  mean {2:N2}" -f $label, $placed.Count, $mean
}
"saved $Out"
