@echo off
cd /d %~dp0
set PROMPTS_MODULE=
for %%N in (1 2 3) do (
  echo [run %%N] generating 100 responses
  py -X utf8 response_matrix.py --call
  copy /Y response_matrix.csv stab_run%%N.csv >nul
  py -X utf8 response_check.py stab_run%%N.csv > stab_check%%N.txt
)
echo DONE
