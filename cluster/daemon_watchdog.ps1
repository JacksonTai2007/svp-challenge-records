# daemon_watchdog.ps1 -- restart cluster/mission_daemon.py when its heartbeat file is stale or the process is gone.
$root = './'
$latest = Join-Path $root 'state\daemon_latest.json'
$log = Join-Path $root 'state\daemon_watchdog.log'
$py = 'python'
$proc = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*mission_daemon*' }
$ageSec = 999999
if (Test-Path $latest) { $ageSec = [int]((Get-Date) - (Get-Item $latest).LastWriteTime).TotalSeconds }
$stamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
if ($proc -and $ageSec -lt 420) { exit 0 }
if ($proc -and $ageSec -ge 420) {
  Add-Content $log "$stamp daemon pid $($proc.ProcessId) alive but heartbeat stale ($ageSec s) -> killing"
  foreach ($p in @($proc)) { try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop } catch {} }
  Start-Sleep -Seconds 3
}
$cl = 'cmd.exe /c "cd /d ' + $root + ' && ' + $py + ' -X utf8 cluster\mission_daemon.py --loop --interval 90 >> state\daemon_stdout.log 2>&1"'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cl; CurrentDirectory = $root }
Add-Content $log "$stamp daemon restarted by watchdog (heartbeat age $ageSec s, proc present=$([bool]$proc)) rc=$($r.ReturnValue) cmdpid=$($r.ProcessId)"
