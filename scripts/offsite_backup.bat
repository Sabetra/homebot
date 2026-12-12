@echo off
rem ============================================================
rem  bot6 finance.db - woechentliches verschluesseltes Backup (GPG)
rem  Ziel: F:\homebot_backups_offsite\ (Platte OUTSIDE of C:\)
rem  Setup (einmalig):  gpg installiert + Passwortdatei
rem      F:\homebot_backups_offsite\.gpg_pass  (ACL: nur PC/Admin)
rem  Aufruf:  scripts\offsite_backup.ps1  (oder woechentliches Task)
rem ============================================================
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0offsite_backup.ps1"
exit /b %ERRORLEVEL%
