@echo off
cd /d %~dp0
set PROMPTS_MODULE=prompts_v3
py -X utf8 -u eval_response.py gen --questions-file final_questions.txt --emotions SAD,ANGRY,SURPRISE,DOUBT --reps 2 --tag f_cur > f_cur_gen.log
py -X utf8 -u eval_response.py judge --tag f_cur > f_cur_judge.log
py -X utf8 eval_response.py report --tag f_cur > f_cur_report_stdout.log
set PROMPTS_MODULE=prompts_v3_try2
py -X utf8 -u eval_response.py gen --questions-file final_questions.txt --emotions SAD,ANGRY,SURPRISE,DOUBT --reps 2 --tag f_new > f_new_gen.log
py -X utf8 -u eval_response.py judge --tag f_new > f_new_judge.log
py -X utf8 eval_response.py report --tag f_new > f_new_report_stdout.log
set PROMPTS_MODULE=
echo DONE
