-- 崩铁高难副本表（模块 5）— 混沌/虚构/异相仲裁/末日幻影
CREATE DATABASE IF NOT EXISTS starrail_assistant DEFAULT CHARSET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
USE starrail_assistant;

CREATE TABLE IF NOT EXISTS endgame_dungeon (
    dungeon_id INT AUTO_INCREMENT PRIMARY KEY,
    dungeon_type ENUM('混沌回忆','虚构叙事','异相仲裁','末日幻影') NOT NULL,
    level_no VARCHAR(16) NOT NULL,
    boss_name VARCHAR(64) NOT NULL,
    weakness_element VARCHAR(32) NOT NULL,
    weakness_path VARCHAR(32),
    key_mechanic TEXT NOT NULL,
    recommended_team_tags VARCHAR(128),
    notes TEXT,
    source_post_id VARCHAR(32),
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uk_dungeon (dungeon_type, level_no, boss_name)
);

DELETE FROM endgame_dungeon WHERE dungeon_type IN ('差分宇宙', '历战余响');

INSERT INTO endgame_dungeon
(dungeon_type, level_no, boss_name, weakness_element, weakness_path, key_mechanic, recommended_team_tags, notes) VALUES
('混沌回忆','第12层','可可利亚','火,雷,虚数','毁灭,智识','召唤寒潮护盾，破盾前输出受限，需高频破韧','破韧,持续输出','优先击破护盾再输出'),
('虚构叙事','第4层','银枝','冰,量子,虚数','智识,巡猎','敌方数量多，适合智识群攻与清场','群攻,追加攻击,清场','智识角色表现优异'),
('异相仲裁','王棋关卡','王棋','火,雷,虚数','多队,裁决象限','3骑士+1王棋；建议先通骑士阻断能量再挑战王棋；可选裁决象限增益','多队,骑士,王棋,裁决象限','每版本更新；3队骑士分别挑战'),
('末日幻影','难度4','当期首领','冰,量子,虚数','巡猎,毁灭','常驻高难挑战；需满星通关历史最高层解锁后续内容','单体爆发,破韧,生存','与混沌/虚构并列的忘却之庭玩法');
