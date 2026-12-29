# Ratchet: Gladiator PC: one-time setup.
#  1. asks for your disc image of Ratchet: Gladiator (Europe, Australia) (En,Fr,De,Es,It), SCES-53285, and checks it;
#  2. optionally builds the Russian edition next to the game (gladiator_ru.dpatch, 4.4 GB free space needed);
#  3. writes gladiator.cfg for Play.bat and offers a desktop shortcut.
param([string]$Iso, [ValidateSet('ask','yes','no')][string]$Russian = 'ask', [ValidateSet('ask','yes','no')][string]$Shortcut = 'ask')
$ErrorActionPreference = 'Stop'
$isRu = (Get-UICulture).TwoLetterISOLanguageName -eq 'ru'
function L([string]$en, [string]$ru) { if ($isRu) { $ru } else { $en } }
$here = $PSScriptRoot
$EU_SIZE = 4420075520
$EU_SHA1 = '092b5cf23f309b8426cdec2b8a871da939c2bbf7'

# SHA-1 through .NET: Get-FileHash is missing when Setup.bat is started from PowerShell 7
function Sha1([string]$path) {
    $h = [System.Security.Cryptography.SHA1]::Create(); $f = [System.IO.File]::OpenRead($path)
    try { return -join ($h.ComputeHash($f) | ForEach-Object { $_.ToString('x2') }) } finally { $f.Close(); $h.Dispose() }
}

function Ask([string]$q, [string]$answer = 'ask') {
    if ($answer -ne 'ask') { return $answer -eq 'yes' }
    $a = Read-Host "$q $(L '[Y/n]' '[Д/н]')"
    return ($a -eq '' -or $a -match '^(y|yes|д|да)$')
}

Write-Host (L 'Ratchet: Gladiator PC - setup' 'Ratchet: Gladiator PC - установка') -ForegroundColor Cyan
if (-not $Iso) {
    Write-Host (L 'Choose your disc image: Ratchet - Gladiator (Europe, Australia) (En,Fr,De,Es,It).iso' 'Выбери образ диска: Ratchet - Gladiator (Europe, Australia) (En,Fr,De,Es,It).iso')
    Add-Type -AssemblyName System.Windows.Forms
    $dlg = New-Object System.Windows.Forms.OpenFileDialog
    $dlg.Filter = 'PS2 (*.iso)|*.iso|*.*|*.*'
    $dlg.Title = 'Ratchet: Gladiator (EU) ISO'
    if ($dlg.ShowDialog() -ne 'OK') { Write-Host (L 'Cancelled.' 'Отменено.'); exit 1 }
    $Iso = $dlg.FileName
}
$Iso = (Get-Item -LiteralPath $Iso).FullName

$len = (Get-Item -LiteralPath $iso).Length
if ($len -ne $EU_SIZE) {
    Write-Host (L "This image is $len bytes; the EU disc (SCES-53285) is $EU_SIZE." "Размер этого образа $len байт, а у европейского диска (SCES-53285) $EU_SIZE.") -ForegroundColor Yellow
    Write-Host (L 'Other versions (USA, Japan, other dumps) are not supported yet.' 'Другие версии (США, Япония, другие копии) пока не поддерживаются.')
    exit 1
}
Write-Host (L 'Checking the image (SHA-1, about a minute)...' 'Проверяю образ (SHA-1, около минуты)...')
$sha = Sha1 $iso
if ($sha -ne $EU_SHA1) {
    Write-Host (L "SHA-1 $sha does not match the EU disc ($EU_SHA1)." "SHA-1 $sha не совпадает с европейским диском ($EU_SHA1).") -ForegroundColor Yellow
    if (-not (Ask (L 'Use it anyway?' 'Всё равно использовать?'))) { exit 1 }
}
$play = $iso

$patch = Join-Path $here 'gladiator_ru.dpatch'
if ((Test-Path -LiteralPath $patch) -and (Ask (L 'Install the Russian translation (a second, Russian disc image next to the game, 4.4 GB)?' 'Поставить русский перевод (рядом с игрой появится второй образ, 4,4 ГБ)?') $Russian)) {
    $ru = Join-Path $here 'Gladiator_RU.iso'
    & (Join-Path $here 'apply_ru_patch.ps1') -Source $iso -Output $ru -Patch $patch
    $play = $ru
    Write-Host (L 'Russian edition ready. Pick "Russian" in the game language menu.' 'Русская версия готова. Выбери русский в меню языков игры.') -ForegroundColor Green
}

# UTF-8 without a byte order mark: the path may hold any letters
[System.IO.File]::WriteAllText((Join-Path $here 'gladiator.cfg'), "ISO=$play`r`n", (New-Object System.Text.UTF8Encoding($false)))
Write-Host "$(L 'Disc image' 'Образ диска'): $play"

if (Ask (L 'Create a desktop shortcut?' 'Создать ярлык на рабочем столе?') $Shortcut) {
    $sh = New-Object -ComObject WScript.Shell
    $lnk = $sh.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'Ratchet Gladiator PC.lnk'))
    $lnk.TargetPath = Join-Path $here 'Play.bat'
    $lnk.WorkingDirectory = $here
    $lnk.IconLocation = (Join-Path $here 'dl-play.exe') + ',0'
    $lnk.WindowStyle = 1 # CreateShortcut keeps the old value of an existing shortcut
    $lnk.Save()
}
Write-Host (L 'Done. Start the game with Play.bat (or the desktop shortcut).' 'Готово. Запускай игру через Play.bat или ярлык.') -ForegroundColor Green
