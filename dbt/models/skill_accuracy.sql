select s.skill, count(*) as attempts, avg(f.correct) as share_correct
from fact_attempt as f
join dim_skill as s using (skill_id)
group by s.skill
