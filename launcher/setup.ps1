# Ratchet: Gladiator PC: one-time setup.
#  1. asks for your disc image of Ratchet: Gladiator (Europe, Australia) (En,Fr,De,Es,It), SCES-53285, and checks it;
#  2. optionally builds the Russian edition next to the game (gladiator_ru.dpatch, 4.4 GB free space needed);
#  3. writes gladiator.cfg for Play.bat and offers a desktop shortcut.
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$EU_SIZE = 4420075520
$EU_SHA1 = '092b5cf23f309b8426cdec2b8a871da939c2bbf7'

function Ask([string]$q) {
    $a = Read-Host "$q [Y/n]"
    return ($a -eq '' -or $a -match '^(y|yes)$')
}

Write-Host 'Ratchet: Gladiator PC - setup' -ForegroundColor Cyan
Write-Host 'Choose your disc image: Ratchet - Gladiator (Europe, Australia) (En,Fr,De,Es,It).iso'
Add-Type -AssemblyName System.Windows.Forms
$dlg = New-Object System.Windows.Forms.OpenFileDialog
$dlg.Filter = 'PS2 disc image (*.iso)|*.iso|All files (*.*)|*.*'
$dlg.Title = 'Ratchet: Gladiator (EU) disc image'
if ($dlg.ShowDialog() -ne 'OK') { Write-Host 'Cancelled.'; exit 1 }
$iso = $dlg.FileName

$len = (Get-Item -LiteralPath $iso).Length
if ($len -ne $EU_SIZE) {
    Write-Host "This image is $len bytes; the EU disc (SCES-53285) is $EU_SIZE." -ForegroundColor Yellow
    Write-Host 'Other versions (USA, Japan, other dumps) are not supported yet.'
    exit 1
}
Write-Host 'Checking the image (SHA-1, about a minute)...'
$sha = (Get-FileHash -LiteralPath $iso -Algorithm SHA1).Hash.ToLower()
if ($sha -ne $EU_SHA1) {
    Write-Host "SHA-1 $sha does not match the EU disc ($EU_SHA1)." -ForegroundColor Yellow
    if (-not (Ask 'Use it anyway?')) { exit 1 }
}
$play = $iso

$patch = Join-Path $here 'gladiator_ru.dpatch'
if ((Test-Path $patch) -and (Ask 'Install the Russian translation (a second, Russian disc image next to the game, 4.4 GB)?')) {
    $ru = Join-Path $here 'Gladiator_RU.iso'
    & (Join-Path $here 'apply_ru_patch.ps1') -Source $iso -Output $ru -Patch $patch
    $play = $ru
    Write-Host 'Russian edition ready. Pick "Russian" in the game language menu.' -ForegroundColor Green
}

Set-Content -LiteralPath (Join-Path $here 'gladiator.cfg') -Value "ISO=$play" -Encoding ASCII
Write-Host "Disc image: $play"

if (Ask 'Create a desktop shortcut?') {
    $sh = New-Object -ComObject WScript.Shell
    $lnk = $sh.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'Ratchet Gladiator PC.lnk'))
    $lnk.TargetPath = Join-Path $here 'Play.bat'
    $lnk.WorkingDirectory = $here
    $lnk.IconLocation = (Join-Path $here 'dl-play.exe') + ',0'
    $lnk.Save()
}
Write-Host 'Done. Start the game with Play.bat (or the desktop shortcut).' -ForegroundColor Green
