@echo off
rem Builds and starts Esper in Docker. Everything is also written to deploy.log.
cd /d "%~dp0"
echo Building and starting Esper. The first build downloads about 5 GB and can take 10-20 minutes.
echo Progress is saved to deploy.log in this folder. Leave this window open.
echo ==== START %date% %time% > deploy.log
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> deploy.log 2>&1
docker version --format "docker server {{.Server.Version}}" >> deploy.log 2>&1
docker compose version >> deploy.log 2>&1
echo ==== BUILD >> deploy.log
docker compose up -d --build esper >> deploy.log 2>&1
echo ==== BUILD EXIT %errorlevel% >> deploy.log
set n=0
:wait
set /a n+=1
curl -fsS http://127.0.0.1:8090/healthz >> deploy.log 2>&1 && goto ok
if %n% geq 60 goto fail
timeout /t 10 /nobreak >nul
goto wait
:ok
echo. >> deploy.log
echo ==== STATUS >> deploy.log
curl -fsS http://127.0.0.1:8090/api/status >> deploy.log 2>&1
echo. >> deploy.log
docker compose logs --tail 60 esper >> deploy.log 2>&1
echo ==== DONE OK >> deploy.log
echo.
echo Esper is running: http://localhost:8090
start http://localhost:8090
pause
exit /b 0
:fail
docker compose logs --tail 120 esper >> deploy.log 2>&1
echo ==== DONE FAILED >> deploy.log
echo Esper did not start. Details are in deploy.log.
pause
exit /b 1
