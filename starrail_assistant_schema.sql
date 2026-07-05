-- 崩铁智能助手 MySQL 全量 schema（高难副本 + 版本资讯 + 同步日志）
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
    source_post_id VARCHAR(32) COMMENT '米游社帖子 ID',
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uk_schedule (game, schedule_type, title, start_at),
    INDEX idx_active (game, is_active, start_at, end_at)
) COMMENT '卡池与活动日程';

CREATE TABLE IF NOT EXISTS abyss_rotation (
    id INT AUTO_INCREMENT PRIMARY KEY,
    game VARCHAR(16) NOT NULL DEFAULT 'hsr',
    mode ENUM('混沌回忆','虚构叙事') NOT NULL,
    period_label VARCHAR(64) NOT NULL COMMENT '期数标签',
    start_at DATETIME NOT NULL,
    end_at DATETIME NOT NULL,
    floor_buff TEXT NOT NULL COMMENT '当期 Buff 描述',
    enemy_info TEXT COMMENT '重点敌人/层数',
    recommended_tags VARCHAR(256) COMMENT '推荐命途/属性标签',
    source_post_id VARCHAR(32) COMMENT '米游社帖子 ID',
    is_current BOOLEAN DEFAULT FALSE COMMENT '是否当期',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uk_abyss (game, mode, period_label, start_at),
    INDEX idx_current (game, mode, is_current)
) COMMENT '混沌/虚构当期 Buff';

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
    source_post_id VARCHAR(32) COMMENT '米游社帖子 ID',
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uk_dungeon (dungeon_type, level_no, boss_name),
    INDEX idx_type (dungeon_type, is_active)
) COMMENT '高难副本机制与配队标签';

CREATE TABLE IF NOT EXISTS starrail_sync_log (
    source_key VARCHAR(128) NOT NULL PRIMARY KEY,
    source_site ENUM('mihoyo','bwiki') NOT NULL,
    category ENUM('schedule','abyss','dungeon') NOT NULL,
    subject VARCHAR(256),
    synced_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) COMMENT '米游社/BWiki 已同步记录';
