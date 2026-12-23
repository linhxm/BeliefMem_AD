# v009 (docs/v009.md, Part IV): dev pilots, radius check, rotation-fix reruns. Finished runs are skipped, so it can be restarted.
Set-Location E:\minhnhat\PRJ\BeliefMem_AD; $env:PYTHONIOENCODING='utf-8'
function Start-Run($tag, $rest) {
  New-Item -ItemType Directory -Force "runs\$tag" | Out-Null
  Start-Process .\.venv\Scripts\python.exe -ArgumentList "scripts/run.py --tag $tag $rest --threads 4" -WindowStyle Hidden -PassThru -RedirectStandardOutput "runs\$tag\run.out" -RedirectStandardError "runs\$tag\err.out"
}
$dev='--seeds 0 --train_logs 600 --dev_logs 100'
$b=@(); foreach ($m in 'BeliefMem','BeliefMem-LX','BeliefMem-neg') { $b += Start-Run "v009_dev/$m" "--models $m $dev" }
$b | ForEach-Object { $_.WaitForExit() }
$b=@(); $b += Start-Run "v009_dev/detrad" "--models BeliefMem GRU-beta $dev --det_rad"
$b += Start-Run "v009_rot/a" "--models KF-Decay BGM-robust-beta --seeds 0"
$b += Start-Run "v009_rot/b" "--models KF-Decay BGM-robust-beta --seeds 1"
$b | ForEach-Object { $_.WaitForExit() }
(Start-Run "v009_rot/c" "--models KF-Decay BGM-robust-beta --seeds 2").WaitForExit()
"finished" | Out-File runs\v009_dev\queue.out
