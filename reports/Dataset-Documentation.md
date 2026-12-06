# OULAD — Dataset Documentation

## Overview
The **Open University Learning Analytics Dataset (OULAD)** captures student demographics, enrollments, assessment scores, and Virtual Learning Environment (VLE) clickstream logs from the Open University (UK). It covers **7 courses (modules)** across **B** (February) and **J** (October) semester presentations, totaling **32,593 student enrollments** and **10.65M+ daily interaction logs**.

Because a student can enroll in multiple courses, the unique enrollment key is **`(code_module, code_presentation, id_student)`**.

---

## Tables Breakdown

| Table | Rows | Key | Purpose & Core Contents |
| :--- | ---: | :--- | :--- |
| **`courses.csv`** | 22 | `(code_module, code_presentation)` | Defines each course, semester presentation (`B`/`J`), and total length in days. |
| **`studentInfo.csv`** | 32,593 | `(code_module, code_presentation, id_student)` | Stores student demographics (`gender`, `age_band`, `region`, `highest_education`, `imd_band`, `disability`), prior attempts, and `final_result` (`Pass`, `Distinction`, `Fail`, `Withdrawn`). |
| **`studentRegistration.csv`** | 32,593 | `(code_module, code_presentation, id_student)` | Tracks registration and withdrawal days relative to course start (`NaN` in `date_unregistration` means the student did not withdraw). |
| **`assessments.csv`** | 206 | `id_assessment` | Lists all course assessments (`TMA`, `CMA`, `Exam`), due dates, and grading weights. |
| **`studentAssessment.csv`** | 173,912 | `(id_assessment, id_student)` | Records each student's submission day, `is_banked` flag, and `score` (0–100). |
| **`vle.csv`** | 6,364 | `id_site` | Catalogs all VLE learning materials and their `activity_type` (e.g., `forumng`, `oucontent`, `quiz`, `resource`). |
| **`studentVle.csv`** | 10,655,280 | `(code_module, code_presentation, id_student, id_site, date)` | Logs daily student engagement (`sum_click`) on each VLE resource. |

---

## Relational Links
- **Student Profile:** `studentInfo` + `studentRegistration` + `courses` → joined on `(code_module, code_presentation, id_student)` and `(code_module, code_presentation)`.
- **Assessments:** `studentAssessment` + `assessments` → joined on `id_assessment`.
- **VLE Activity:** `studentVle` + `vle` → joined on `(code_module, code_presentation, id_site)`.