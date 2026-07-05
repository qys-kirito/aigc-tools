-- 崩铁版本资讯表：卡池 / 活动 / 深渊 Buff
CREATE DATABASE IF NOT EXISTS starrail_assistant DEFAULT CHARSET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
USE starrail_assistant;

CREATE TABLE IF NOT EXISTS game_schedule (
    id INT AUTO_INCREMENT PRIMARY KEY,
    game VARCHAR(16) NOT NULL DEFAULT 'hsr' COMMENT '游戏标识',
    schedule_type ENUM('卡池','活动','版本','维护') NOT NULL COMMENT '日程类型',
    title VARCHAR(128) NOT NULL COMMENT '标题',
    subtitle VARCHAR(128) COMMENT '副标题，如 UP 角色名',
    start_at DATETIME NOT NULL,
    end_at DATETIME NOT NULL,
    detail TEXT COMMENT '详细说明',
    tags VARCHAR(256) COMMENT '标签，分号分隔',
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_active (game, is_active, start_at, end_at)
) COMMENT '卡池与活动日程';

CREATE TABLE IF NOT EXISTS abyss_rotation (
    id INT AUTO_INCREMENT PRIMARY KEY,
    game VARCHAR(16) NOT NULL DEFAULT 'hsr',
    mode ENUM('混沌回忆','虚构叙事') NOT NULL,
    period_label VARCHAR(64) NOT NULL COMMENT '期数标签，如 3.2上期',
    start_at DATETIME NOT NULL,
    end_at DATETIME NOT NULL,
    floor_buff TEXT NOT NULL COMMENT '当期 Buff 描述',
    enemy_info TEXT COMMENT '重点敌人/层数',
    recommended_tags VARCHAR(256) COMMENT '推荐命途/属性标签',
    is_current BOOLEAN DEFAULT FALSE COMMENT '是否当期',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_current (game, mode, is_current)
) COMMENT '混沌/虚构当期 Buff';

INSERT INTO game_schedule
(game, schedule_type, title, subtitle, start_at, end_at, detail, tags, is_active) VALUES
('hsr', '卡池', '角色活动跃迁', '流萤', '2026-06-18 10:00:00', '2026-07-08 14:00:00',
 'UP 五星流萤；四星加拉赫/米沙/雪衣', '流萤;角色跃迁;UP', 1),
('hsr', '活动', '巡星之礼', '2.x 版本签到', '2026-06-18 10:00:00', '2026-07-29 14:00:00',
 '累计登录领取星琼', '签到;星琼', 1),
('hsr', '活动', '花藏繁生', '双倍花萼', '2026-06-20 04:00:00', '2026-06-27 04:00:00',
 '拟造花萼（金）/（赤）掉落翻倍', '双倍;材料', 1);

INSERT INTO abyss_rotation
(game, mode, period_label, start_at, end_at, floor_buff, enemy_info, recommended_tags, is_current) VALUES
('hsr', '混沌回忆', '3.2 上期', '2026-06-16 04:00:00', '2026-06-30 04:00:00',
 '击破后行动提前并提升暴伤', '10 层神主日；12 层可可利亚', '击破;巡猎;毁灭', 1),
('hsr', '虚构叙事', '3.2 上期', '2026-06-16 04:00:00', '2026-06-30 04:00:00',
 '追加攻击伤害提升，智识角色额外增益', '本期银枝/砂金', '追加攻击;智识;群攻', 1);
