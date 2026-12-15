# Route search for one departure time, from fresh JPL data.
#   powershell -ExecutionPolicy Bypass -File tools\route_at.ps1 -Kst "2026-12-25 18:00"
# Run from the CudaRuntime1 folder after building Release x64. Writes everything to out\<name>\
# and prints the command that shows the route in the viewer.
param(
    [Parameter(Mandatory = $true)][string]$Kst,   # departure time, Korea Standard Time (UTC+9)
    [double]$Days = 7,                            # length of the ephemeris
    [string]$Exe = ".\x64\Release\CudaRuntime1.exe"
)
$ErrorActionPreference = "Stop"
$t = [datetime]::ParseExact($Kst, [string[]]@("yyyy-MM-dd HH:mm", "yyyy-MM-dd HH:mm:ss"), [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::None)
$utc = $t.AddHours(-9)
$name = "route_" + $t.ToString("yyyyMMdd_HHmm") + "KST"
$dir = "out\$name"
New-Item -ItemType Directory -Force $dir | Out-Null
$utcText = $utc.ToString("yyyy-MM-dd HH:mm:ss")

python tools\fetch_nasa_bodies.py --utc $utcText --out "$dir\bodies.txt" --check-out "$dir\horizons_plus7d.txt" --cache out\nasa_cache
if ($LASTEXITCODE -ne 0) { throw "fetch failed" }
& $Exe --generate-ephemeris --bodies "$dir\bodies.txt" --days $Days --out "$dir\ephemeris.bin"
if ($LASTEXITCODE -ne 0) { throw "ephemeris generation failed" }
& $Exe --headless --check horizons --bodies "$dir\bodies.txt" --horizons "$dir\horizons_plus7d.txt" --out-dir "$dir\"
& $Exe --headless --search --ephemeris "$dir\ephemeris.bin" --start-frame 0 --out-dir "$dir\"
Write-Host ""
Write-Host "Watch it:  $Exe --ephemeris $dir\ephemeris.bin --out-dir $dir"
