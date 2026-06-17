"""MySQL 数据库连接与表管理。"""
import pymysql
from config.settings import (
    MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE,
)


def get_connection():
    return pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DATABASE,
        charset="utf8mb4",
    )


def init_database():
    """创建 batches 和 questions 表（如不存在）。"""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS batches (
                    id VARCHAR(64) PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    source_type ENUM('textbook', 'knowledge_point', 'contest_reference'),
                    question_plan JSON,
                    total_questions INT DEFAULT 0,
                    passed_questions INT DEFAULT 0,
                    status ENUM('pending', 'processing', 'completed', 'failed') DEFAULT 'pending',
                    json_path VARCHAR(500),
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS questions (
                    id VARCHAR(64) PRIMARY KEY,
                    batch_id VARCHAR(64) NOT NULL,
                    question_type ENUM('single_choice', 'multi_choice', 'fill_blank',
                                       'true_false', 'matching', 'simulation'),
                    difficulty ENUM('primary', 'junior', 'senior'),
                    subject VARCHAR(255),
                    stem TEXT,
                    options_text TEXT,
                    answer_text VARCHAR(500),
                    explanation_text TEXT,
                    source VARCHAR(255),
                    content JSON NOT NULL,
                    images JSON DEFAULT NULL,
                    quality_score DECIMAL(3,2) DEFAULT NULL,
                    quality_pass TINYINT(1) DEFAULT 1,
                    retry_count INT DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_batch_id (batch_id),
                    INDEX idx_question_type (question_type),
                    INDEX idx_difficulty (difficulty)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
        conn.commit()
        print("✅ MySQL 表初始化完成")
    finally:
        conn.close()


if __name__ == "__main__":
    init_database()
