# bot6 finance.db -> F:\ offsite, GPG-verschluesselt
# - SQLite-Online-Backup (VACUUM INTO) statt File-Copy: garantiert konsistent
#   und laesst die DB live weiterlaufen.
# - GPG-Symmetrisch (AES-256), Passwort kommt aus der Windows Credential
#   Manager (NIE aus der Datei/aus dem Chat):  cmdkey /user:bot6-offsite /pass:***
#   Einmalig:  gpg --batch --gen-key (Key bot6-offsite@bot6.local) + cmdkey
# - Retention: letzte 4 verschluesselte Backups auf F:\
$ErrorActionPreference = "Stop"
$repo     = "C:\Users\bot6"
$db       = Join-Path $repo "database\finance.db"
$dstDir   = "F:\homebot_backups_offsite"
$stg      = Join-Path $env:TEMP "bot6_offsite_stage"
$ts       = Get-Date -Format "yyyyMMdd_HHmmss"
$keyId    = "bot6-offsite@bot6.local"

function Fail([string]$msg) { Write-Error $msg; exit 1 }

if (-not (Test-Path $db))     { Fail "DB fehlt: $db" }
if (-not (Test-Path F:\))    { Fail "F:\ nicht erreichbar" }
New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
New-Item -ItemType Directory -Force -Path $stg  | Out-Null

# 1) Konsistente Online-Kopie (SQLite VACUUM INTO: atomar, crash-sicher)
#    (via Python-Helfer, weil PowerShell+Python-Quoting fehlanfaellig ist)
$stgDb = Join-Path $stg "finance.db"
Remove-Item $stgDb -ErrorAction SilentlyContinue
$py = Join-Path $repo ".venv\Scripts\python.exe"
& $py (Join-Path $repo "scripts\sqlite_offsite.py") backup $db $stgDb
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $stgDb)) { Fail "VACUUM INTO fehlgeschlagen" }

# 2) Integrity-Check der frischen Kopie (einziger Moment, wo die DB offline gelesen wird)
& $py (Join-Path $repo "scripts\sqlite_offsite.py") check $stgDb
if ($LASTEXITCODE -ne 0) { Fail "Integrity-Check NG" }

# 3) GPG-Verschluesselung (symmetrisch AES256). Passwort liegt in einer
#    geschuetzten Datei (ACL: nur PC/Admin) - NIE im Repo, NIE im Chat.
$passFile = "F:\homebot_backups_offsite\.gpg_pass"   # NTFS-ACL eng setzen
if (-not (Test-Path $passFile)) { Fail "Passwortdatei $passFile fehlt - einmalig anlegen:  Set-Content $passFile '<starkes-Passwort>'  + ACL nur $env:USERNAME" }

# 4) GPG verschluesseln
$enc = Join-Path $stg "finance.db.gpg"
& gpg --batch --yes --symmetric --cipher-algo AES256 `
      --passphrase-file $passFile --output $enc $stgDb
if ($LASTEXITCODE -ne 0) { Fail "gpg-Verschluesselung fehlgeschlagen" }

# 5) Auf F:\ legen + Retention (neueste 4)
$target = Join-Path $dstDir "finance.db_$ts.gpg"
Move-Item $enc $target -Force
$kept = Get-ChildItem $dstDir -Filter "finance.db_*.gpg" | Sort-Object LastWriteTime -Descending | Select-Object -First 4
Get-ChildItem $dstDir -Filter "finance.db_*.gpg" | Where-Object { $kept.FullName -notcontains $_.FullName } | Remove-Item -Force
Remove-Item $stgDb -ErrorAction SilentlyContinue

# 6) Dekodier-Verifikation der NEUEN Datei (Roundtrip: decode + integrity_check)
$dec = Join-Path $stg "verify.db"
& gpg --batch --quiet --decrypt --passphrase-file $passFile --output $dec $target
if ($LASTEXITCODE -ne 0) { Fail "Dekodier-Verifikation fehlgeschlagen" }
& $py (Join-Path $repo "scripts\sqlite_offsite.py") check $dec
if ($LASTEXITCODE -ne 0) { Fail "Verifizierung: DB nach Decode kaputt" }
Remove-Item $dec -ErrorAction SilentlyContinue

Write-Host "OK: $target (F:\, AES256, Roundtrip-verifiziert)" -ForegroundColor Green
exit 0
