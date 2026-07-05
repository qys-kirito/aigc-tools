-- 迁移：移除差分宇宙/历战余响，新增异相仲裁/末日幻影
USE starrail_assistant;

DELETE FROM endgame_dungeon WHERE dungeon_type IN ('差分宇宙', '历战余响');

ALTER TABLE endgame_dungeon
  MODIFY dungeon_type ENUM('混沌回忆','虚构叙事','异相仲裁','末日幻影') NOT NULL;

-- 同步日志表升级（兼容旧表）
CREATE TABLE IF NOT EXISTS starrail_sync_log (
    source_key VARCHAR(128) NOT NULL PRIMARY KEY,
    source_site ENUM('mihoyo','bwiki') NOT NULL,
    category ENUM('schedule','abyss','dungeon') NOT NULL,
    subject VARCHAR(256),
    synced_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) COMMENT '双源已同步记录';

INSERT IGNORE INTO starrail_sync_log (source_key, source_site, category, subject)
SELECT CONCAT('mihoyo:', post_id), 'mihoyo', category, subject FROM mihoyo_sync_log;
