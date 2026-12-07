import os
import pymysql
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

DB_CONFIG = {
    "host": os.getenv("MARIADB_HOST", "127.0.0.1"),
    "port": int(os.getenv("MARIADB_PORT", "3306")),
    "user": os.getenv("MARIADB_USER", "root"),
    "password": os.getenv("MARIADB_PASSWORD", "1234"),
    "database": os.getenv("MARIADB_DATABASE", "cv_job_matching"),
    "charset": "utf8mb4",
    "cursorclass": pymysql.cursors.DictCursor,
}


def get_connection():
    return pymysql.connect(**DB_CONFIG)


def init_db() -> None:
    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id INT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
                    job_title VARCHAR(255) NOT NULL,
                    category VARCHAR(100) NOT NULL DEFAULT '',
                    years_required FLOAT NOT NULL DEFAULT 0,
                    clean_skills TEXT NOT NULL,
                    education_text VARCHAR(255) NOT NULL DEFAULT '',
                    job_text MEDIUMTEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )
        conn.commit()



def show_jobs():
    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                    SELECT id , job_title from jobs
                """
            )

            return cursor.fetchall()


def get_job_by_id(job_id: int):
    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                    SELECT id, job_title, category, years_required,
                           clean_skills, education_text, job_text
                    FROM jobs
                    WHERE id = %s
                """,
                (job_id,),
            )
            return cursor.fetchone()

