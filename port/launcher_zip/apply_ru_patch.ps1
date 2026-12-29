# Applies the Russian translation patch (gladiator_ru.dpatch) to the original EU Ratchet: Gladiator ISO.
# Same format and checks as Translation/apply_ru_patch.py, without Python (Windows PowerShell 5.1 or PowerShell 7).
#   powershell -ExecutionPolicy Bypass -File apply_ru_patch.ps1 <original.iso> <output.iso> [gladiator_ru.dpatch]
# Format: 'RUDP' + zlib( u64 src_size, 20-byte src SHA-1, u64 out_size, u32 count, count x (u64 offset, u32 length, bytes) )
param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$Output,
    [string]$Patch = (Join-Path $PSScriptRoot 'gladiator_ru.dpatch')
)
$ErrorActionPreference = 'Stop'

# SHA-1 through .NET: Get-FileHash is missing when Setup.bat is started from PowerShell 7
function Sha1([string]$path) {
    $h = [System.Security.Cryptography.SHA1]::Create(); $f = [System.IO.File]::OpenRead($path)
    try { return -join ($h.ComputeHash($f) | ForEach-Object { $_.ToString('x2') }) } finally { $f.Close(); $h.Dispose() }
}
$full = { param($p) $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p) }
$Source = & $full $Source; $Output = & $full $Output; $Patch = & $full $Patch

$raw = [System.IO.File]::ReadAllBytes($Patch)
if ([System.Text.Encoding]::ASCII.GetString($raw, 0, 4) -ne 'RUDP') { throw "not a RUDP patch: $Patch" }
# zlib stream = 2-byte header + raw deflate (+ adler32, ignored by DeflateStream)
$in = New-Object System.IO.MemoryStream -ArgumentList $raw, 6, ($raw.Length - 6)
$inflate = New-Object System.IO.Compression.DeflateStream($in, [System.IO.Compression.CompressionMode]::Decompress)
$buf = New-Object System.IO.MemoryStream
$inflate.CopyTo($buf)
$d = $buf.ToArray()

$srcSize = [BitConverter]::ToUInt64($d, 0)
$srcSha = -join ($d[8..27] | ForEach-Object { $_.ToString('x2') })
$outSize = [BitConverter]::ToUInt64($d, 28)
$count = [BitConverter]::ToUInt32($d, 36)

$len = (Get-Item -LiteralPath $Source).Length
if ($len -ne $srcSize) { throw "wrong source ISO size ($len): the original EU image 'Ratchet - Gladiator (Europe, Australia) (En,Fr,De,Es,It)' is needed" }
Write-Host 'Checking the ISO (SHA-1)...'
$sha = Sha1 $Source
if ($sha -ne $srcSha) { throw "source ISO hash mismatch ($sha)" }

Write-Host 'Copying the ISO...'
[System.IO.File]::Copy($Source, $Output, $true)
[System.IO.File]::SetAttributes($Output, 'Normal')
$f = [System.IO.File]::Open($Output, 'Open', 'ReadWrite')
try {
    $pos = 40
    for ($i = 0; $i -lt $count; $i++) {
        $off = [BitConverter]::ToUInt64($d, $pos)
        $n = [BitConverter]::ToUInt32($d, $pos + 8)
        $pos += 12
        [void]$f.Seek([int64]$off, 'Begin')
        $f.Write($d, $pos, [int]$n)
        $pos += $n
    }
    $f.SetLength([int64]$outSize)
} finally { $f.Close() }
Write-Host "patched: $Output ($outSize bytes, $count blocks)"
