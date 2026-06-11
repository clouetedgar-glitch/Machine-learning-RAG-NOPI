@echo off
echo Génération des fichiers Python depuis service.proto...
python -m grpc_tools.protoc -I. --python_out=. --pyi_out=. --grpc_python_out=. service.proto
if %ERRORLEVEL% == 0 (
    echo OK — service_pb2.py et service_pb2_grpc.py générés.
) else (
    echo ERREUR — vérifiez que grpcio-tools est installé : pip install grpcio-tools
)
pause
