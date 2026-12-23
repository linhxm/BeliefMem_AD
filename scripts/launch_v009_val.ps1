# v009 (docs/v009.md): val runs. V.2 = defaults. V.4 = -Model BeliefMem-neg -Tag v009_neg -Seeds 0
# Pass -After <pid> to wait for another queue first.
param([int]$After = 0, [string]$Model = 'BeliefMem-LX', [string]$Tag = 'v009_lx', [string]$Seeds = '0 1 2')
Set-Location E:\minhnhat\PRJ\BeliefMem_AD; $env:PYTHONIOENCODING='utf-8'
if ($After) { Wait-Process -Id $After -ErrorAction SilentlyContinue }
$list = -split $Seeds; $threads = [int][math]::Floor(12 / $list.Count)
$b = foreach ($s in $list) {
  $d = "runs\$Tag\s$s"; New-Item -ItemType Directory -Force $d | Out-Null
  Start-Process .\.venv\Scripts\python.exe -ArgumentList "scripts/run.py --tag $Tag/s$s --models $Model --seeds $s --threads $threads" -WindowStyle Hidden -PassThru -RedirectStandardOutput "$d\run.out" -RedirectStandardError "$d\err.out"
}
$b | ForEach-Object { $_.WaitForExit() }
"finished" | Out-File "runs\$Tag\queue.out"
