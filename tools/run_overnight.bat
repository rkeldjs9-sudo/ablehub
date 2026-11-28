@echo off
cd /d %~dp0
echo [A1] new questions, old prompts, FEAR/ANXIOUS only
set PROMPTS_MODULE=prompts_v3
py -X utf8 -u eval_response.py gen --questions-file heldout_questions.txt --emotions FEAR,ANXIOUS --reps 2 --tag ho_old > ho_old_gen.log
py -X utf8 -u eval_response.py judge --tag ho_old > ho_old_judge.log
py -X utf8 eval_response.py report --tag ho_old > ho_old_report_stdout.log
echo [A2] new questions, new prompts, FEAR/ANXIOUS only
set PROMPTS_MODULE=prompts_v3_try
py -X utf8 -u eval_response.py gen --questions-file heldout_questions.txt --emotions FEAR,ANXIOUS --reps 2 --tag ho_new > ho_new_gen.log
py -X utf8 -u eval_response.py judge --tag ho_new > ho_new_judge.log
py -X utf8 eval_response.py report --tag ho_new > ho_new_report_stdout.log
echo [B] new questions, new prompts, all 10 emotions
py -X utf8 -u eval_response.py gen --questions-file heldout_questions.txt --tag ho_all > ho_all_gen.log
py -X utf8 -u eval_response.py judge --tag ho_all > ho_all_judge.log
py -X utf8 eval_response.py report --tag ho_all > ho_all_report_stdout.log
echo DONE
