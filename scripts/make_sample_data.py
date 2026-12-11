"""Generate the SYNTHETIC sample corpus, sample resumes and relevance labels.

Everything here is made up (fictional companies, template-composed text) so the
project runs offline and can be shared publicly.  The generator is seeded, so
running it again reproduces the same files.

Postings describe a skill with its formal phrase; resumes tend to use looser
phrasings of the same skills ("vocabulary mismatch"), which is what the project
studies.  Relevance labels come from the role family the text was generated
for:  2 = same family, 1 = adjacent family, 0 = otherwise.  These labels are a
design choice of the sample data, not independent human judgements.

    python scripts/make_sample_data.py
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from resumematch.text import SKILLS  # noqa: E402

SEED = 410
JOBS_PER_FAMILY = 8
RESUMES_PER_FAMILY = 2

FAMILIES = {
    "ml_engineer": dict(
        titles=["Machine Learning Engineer", "ML Engineer, Ranking", "Senior Machine Learning Engineer",
                "Applied ML Engineer", "ML Infrastructure Engineer"],
        duties=["Build and deploy machine learning models that power ranking and recommendation features.",
                "Own training pipelines, feature stores, and low-latency model serving.",
                "Partner with data scientists to move prototypes into production.",
                "Monitor model drift and retrain on fresh data.",
                "Optimize inference cost and latency on GPUs.",
                "Write reliable, tested code for experimentation and evaluation."],
        bullets=["Trained and shipped a gradient-boosted ranking model that lifted click-through by 8%.",
                 "Reduced inference latency by 40% by quantizing models and batching requests.",
                 "Built an automated retraining job that kept production models fresh.",
                 "Created a feature pipeline feeding both offline training and online predictions.",
                 "Set up dashboards that alert when prediction quality degrades.",
                 "Ran offline and online experiments to validate each model release."],
        skills=["python", "pytorch", "tensorflow", "scikit-learn", "mlops", "docker", "kubernetes", "aws",
                "sql", "deep learning"],
        adjacent=["ai_engineer", "data_scientist", "data_engineer"]),
    "data_scientist": dict(
        titles=["Data Scientist", "Senior Data Scientist", "Data Scientist, Growth", "Product Data Scientist",
                "Applied Scientist"],
        duties=["Analyze large datasets to uncover insights that guide product and business decisions.",
                "Design and analyze experiments to measure the impact of new features.",
                "Build predictive models for churn, demand, and customer lifetime value.",
                "Communicate findings to non-technical stakeholders through clear narratives and visuals.",
                "Define metrics and own the analytical roadmap for a product area.",
                "Collaborate with engineers to productionize analyses."],
        bullets=["Modeled customer churn with logistic regression and boosted trees, informing a retention campaign.",
                 "Designed randomized tests that quantified a 5% conversion improvement.",
                 "Presented weekly findings to leadership and recommended roadmap changes.",
                 "Cleaned and joined messy data from several sources into analysis-ready tables.",
                 "Built dashboards tracking core business metrics for the growth team.",
                 "Forecasted weekly demand to guide inventory planning."],
        skills=["python", "sql", "statistics", "a/b testing", "scikit-learn", "pandas", "machine learning",
                "data visualization", "forecasting", "tableau"],
        adjacent=["ml_engineer", "ai_engineer", "data_analyst"]),
    "ai_engineer": dict(
        titles=["AI Engineer", "LLM Application Engineer", "Agentic AI Engineer", "Applied AI Engineer",
                "AI Automation Engineer"],
        duties=["Design and ship LLM-powered features and autonomous workflows for customers.",
                "Build retrieval pipelines that ground model responses in company knowledge.",
                "Orchestrate multi-step agents that call tools and APIs reliably.",
                "Evaluate model quality with automated test suites and human review.",
                "Optimize prompts, context, cost, and latency for production use.",
                "Integrate AI capabilities into existing products and internal tools."],
        bullets=["Built an automation system that triages support tickets using language models and routes them to the right team.",
                 "Implemented document search with embeddings so answers cite their sources.",
                 "Created multi-step assistants that call internal tools to complete tasks end to end.",
                 "Wrote evaluation harnesses to catch regressions before each release.",
                 "Cut model cost by 35% through prompt trimming and caching.",
                 "Deployed the service behind an API used by several internal teams."],
        skills=["python", "llm", "rag", "langchain", "langgraph", "vector databases", "prompt engineering",
                "agentic ai", "fastapi", "docker"],
        adjacent=["ml_engineer", "data_scientist", "solutions_engineer", "backend_engineer"]),
    "data_engineer": dict(
        titles=["Data Engineer", "Senior Data Engineer", "Analytics Engineer", "Data Platform Engineer",
                "Streaming Data Engineer"],
        duties=["Design, build, and maintain scalable batch and streaming data pipelines.",
                "Model warehouse tables that analysts and scientists rely on.",
                "Ensure data quality with testing, monitoring, and lineage tracking.",
                "Optimize query performance and storage costs.",
                "Orchestrate daily workflows and recover gracefully from failures.",
                "Partner with analytics teams to define reliable datasets."],
        bullets=["Migrated nightly jobs to an orchestrated workflow, cutting failures by 60%.",
                 "Built incremental loads that moved millions of rows per day into the warehouse.",
                 "Wrote tests that caught schema changes before they broke reports.",
                 "Designed star-schema models used by analysts across the company.",
                 "Streamed event data into the lake for near real-time reporting.",
                 "Tuned slow queries, reducing warehouse spend by 25%."],
        skills=["python", "sql", "spark", "airflow", "dbt", "kafka", "snowflake", "aws", "etl", "data modeling"],
        adjacent=["backend_engineer", "data_analyst", "ml_engineer"]),
    "backend_engineer": dict(
        titles=["Backend Engineer", "Software Engineer, Backend", "Senior Backend Engineer",
                "Platform Software Engineer", "Software Engineer, Payments"],
        duties=["Design and build scalable services and APIs that power our product.",
                "Own databases, schemas, and data access patterns.",
                "Write well-tested, maintainable code and participate in code reviews.",
                "Improve reliability, observability, and performance of production systems.",
                "Collaborate with product and frontend teams on new features.",
                "Participate in on-call rotations and incident reviews."],
        bullets=["Built REST endpoints serving thousands of requests per second with sub-100ms latency.",
                 "Designed a relational schema and migration plan for a new billing feature.",
                 "Broke a monolith into independently deployable services.",
                 "Added caching and indexing that halved database load.",
                 "Wrote unit and integration tests covering core payment flows.",
                 "Debugged production incidents and wrote postmortems."],
        skills=["java", "python", "golang", "sql", "postgres", "rest apis", "microservices", "docker", "aws",
                "redis"],
        adjacent=["devops_sre", "data_engineer", "frontend_engineer", "ai_engineer", "solutions_engineer"]),
    "frontend_engineer": dict(
        titles=["Frontend Engineer", "Software Engineer, Web", "Senior Frontend Engineer", "UI Engineer",
                "React Developer"],
        duties=["Build responsive, accessible user interfaces for our web application.",
                "Translate designs into polished, performant components.",
                "Own front-end architecture, state management, and testing.",
                "Improve page speed and core web vitals.",
                "Work closely with designers and backend engineers.",
                "Maintain a shared component library."],
        bullets=["Rebuilt the dashboard in React, improving load time by 45%.",
                 "Created reusable components adopted by three product teams.",
                 "Implemented accessible forms that passed accessibility audits.",
                 "Added end-to-end tests that cut UI regressions.",
                 "Worked with designers to ship a redesigned onboarding flow.",
                 "Integrated the interface with REST and GraphQL services."],
        skills=["javascript", "typescript", "react", "css", "graphql", "rest apis", "git", "ci/cd", "figma",
                "testing"],
        adjacent=["backend_engineer", "mobile_engineer"]),
    "devops_sre": dict(
        titles=["DevOps Engineer", "Site Reliability Engineer", "Platform Engineer", "Cloud Infrastructure Engineer",
                "Senior SRE"],
        duties=["Build and operate the infrastructure that runs our services at scale.",
                "Automate provisioning and deployments with infrastructure as code.",
                "Define reliability targets, monitoring, and alerting for critical systems.",
                "Lead incident response and drive reliability improvements.",
                "Manage container orchestration and cloud cost.",
                "Improve developer experience with fast, safe release pipelines."],
        bullets=["Automated cloud infrastructure with declarative templates, eliminating manual setup.",
                 "Built deployment pipelines that shipped changes safely several times a day.",
                 "Set up dashboards and alerts that reduced time to detect outages.",
                 "Led on-call response and cut mean time to recovery by 50%.",
                 "Moved services onto container orchestration to improve utilization.",
                 "Right-sized cloud resources, saving about 20% on monthly spend."],
        skills=["kubernetes", "terraform", "aws", "docker", "ci/cd", "linux", "monitoring", "python",
                "golang", "sre"],
        adjacent=["backend_engineer", "security_engineer"]),
    "security_engineer": dict(
        titles=["Security Engineer", "Application Security Engineer", "Cloud Security Engineer",
                "Detection Engineer", "Senior Security Analyst"],
        duties=["Protect our systems and customer data by finding and fixing vulnerabilities.",
                "Review architecture and code for security risks.",
                "Monitor for threats and respond to security incidents.",
                "Manage identity, access, and secrets across the organization.",
                "Run assessments and drive remediation with engineering teams.",
                "Build detection and automation to reduce manual security work."],
        bullets=["Performed assessments on web applications and tracked fixes to closure.",
                 "Tuned alert rules that cut false positives by 30%.",
                 "Led response to a phishing incident and documented lessons learned.",
                 "Rolled out sign-on and access policies across the company.",
                 "Scanned dependencies and containers for known weaknesses in CI.",
                 "Trained engineers on secure coding practices."],
        skills=["penetration testing", "siem", "incident response", "iam", "python", "linux", "aws",
                "cloud security", "threat modeling", "vulnerability management"],
        adjacent=["devops_sre", "backend_engineer"]),
    "mobile_engineer": dict(
        titles=["iOS Engineer", "Android Engineer", "Mobile Software Engineer", "Senior iOS Developer",
                "Mobile Engineer, Growth"],
        duties=["Build and ship high-quality native mobile apps used by millions.",
                "Own app architecture, offline support, and release quality.",
                "Profile and improve startup time, memory, and battery use.",
                "Collaborate with designers on smooth, intuitive interactions.",
                "Integrate with backend APIs and push notifications.",
                "Automate testing and app store releases."],
        bullets=["Shipped an app feature used by over a million people.",
                 "Reduced app launch time by 35% through lazy loading and profiling.",
                 "Implemented offline sync so users could work without connectivity.",
                 "Migrated legacy screens to a modern declarative UI framework.",
                 "Automated builds and store submissions.",
                 "Fixed crashes and raised crash-free sessions to 99.8%."],
        skills=["ios", "swift", "android", "kotlin", "react native", "rest apis", "git", "ci/cd", "testing"],
        adjacent=["frontend_engineer", "backend_engineer"]),
    "data_analyst": dict(
        titles=["Data Analyst", "Business Intelligence Analyst", "Senior Data Analyst", "Marketing Analyst",
                "Operations Analyst"],
        duties=["Turn business questions into queries, dashboards, and clear recommendations.",
                "Build and maintain reports that track key performance indicators.",
                "Ensure data accuracy by validating sources and definitions.",
                "Partner with finance, marketing, and operations stakeholders.",
                "Identify trends and anomalies and explain what drives them.",
                "Automate recurring reporting to save team time."],
        bullets=["Built executive dashboards that replaced manual weekly spreadsheets.",
                 "Wrote queries to track marketing campaign performance across channels.",
                 "Found a pricing anomaly that recovered revenue.",
                 "Presented monthly trends to finance and operations leaders.",
                 "Automated recurring reports, saving ten hours per week.",
                 "Standardized metric definitions across teams."],
        skills=["sql", "excel", "tableau", "power bi", "python", "data visualization", "statistics",
                "stakeholder management", "pandas", "forecasting"],
        adjacent=["data_scientist", "data_engineer", "product_manager"]),
    "product_manager": dict(
        titles=["Product Manager", "Senior Product Manager", "Technical Product Manager", "Product Manager, Growth",
                "Associate Product Manager"],
        duties=["Define product vision, strategy, and roadmap in partnership with engineering and design.",
                "Gather customer needs through research and translate them into requirements.",
                "Prioritize the backlog and drive delivery with cross-functional teams.",
                "Define success metrics and analyze results after launch.",
                "Communicate plans and trade-offs to stakeholders and leadership.",
                "Run discovery to validate ideas before committing to build."],
        bullets=["Owned the roadmap for a self-serve product, growing active users by 30%.",
                 "Interviewed customers weekly and turned insights into prioritized requirements.",
                 "Worked with engineers and designers to launch a new onboarding flow.",
                 "Defined success metrics and reviewed results after every release.",
                 "Aligned sales, support, and engineering on a quarterly plan.",
                 "Wrote clear specs and managed trade-offs under tight deadlines."],
        skills=["roadmap", "agile", "stakeholder management", "sql", "a/b testing", "jira", "user research",
                "product analytics", "data visualization"],
        adjacent=["data_analyst", "solutions_engineer"]),
    "solutions_engineer": dict(
        titles=["Solutions Engineer", "Forward Deployed Engineer", "Customer Engineer", "Technical Solutions Architect",
                "Implementation Engineer"],
        duties=["Work directly with customers to scope, build, and deploy solutions to their problems.",
                "Integrate our platform with customer systems and data sources.",
                "Prototype quickly, gather feedback, and iterate in the field.",
                "Translate customer needs into product feedback for engineering.",
                "Write technical documentation and run onboarding and training.",
                "Troubleshoot production issues alongside customer teams."],
        bullets=["Embedded with a client team to deliver an automation solution in six weeks.",
                 "Connected the product to customer databases and third-party systems.",
                 "Ran workshops that trained users and drove adoption.",
                 "Turned field feedback into features that the product team shipped.",
                 "Wrote guides adopted by other customers.",
                 "Resolved urgent customer incidents, keeping a key account renewed."],
        skills=["python", "sql", "rest apis", "javascript", "llm", "aws", "docker", "crm",
                "technical documentation"],
        adjacent=["ai_engineer", "backend_engineer", "product_manager"]),
}

COMPANIES = ["Northwind Labs", "Brightloop", "Cobalt Systems", "Harbor Analytics", "Lumen Works", "Pinecrest Software",
             "Quanta Mobility", "Redwood Cloud", "Silverline Health", "Tandem Robotics", "Umbra Security",
             "Vertex Retail", "Willow Finance", "Zephyr Media", "Atlas Logistics", "Beacon Education",
             "Cedar Energy", "Delta Commerce", "Ember AI", "Fjord Travel"]
LOCATIONS = ["New York, NY", "San Francisco, CA", "Remote (US)", "Chicago, IL", "Austin, TX", "Boston, MA",
             "Seattle, WA", "Newark, NJ"]
INTROS = ["We are a growing team building products that people rely on every day.",
          "Join a collaborative, fast-moving team with a strong engineering culture.",
          "Our mission is to make complex work simple for our customers.",
          "We value curiosity, ownership, and clear communication."]
CLOSERS = ["We offer competitive pay, flexible work, and room to grow.",
           "You will have a real impact from your first month.",
           "We welcome applicants from all backgrounds."]


def phrase_formal(skill):
    return SKILLS[skill][0]


def phrase_loose(skill, rng):
    aliases = SKILLS[skill]
    return rng.choice(aliases[1:]) if len(aliases) > 1 and rng.random() < 0.7 else aliases[0]


def make_job(fam, spec, n, rng):
    skills = rng.sample(spec["skills"], k=min(len(spec["skills"]), rng.randint(6, 8)))
    other = rng.choice([s for f, v in FAMILIES.items() if f != fam for s in v["skills"]])
    duties = rng.sample(spec["duties"], k=4)
    desc = (f"{rng.choice(INTROS)} In this role you will: " + " ".join(duties)
            + f" Requirements: experience with {', '.join(phrase_formal(s) for s in skills)}."
            + f" Nice to have: {phrase_formal(other)}. {rng.choice(CLOSERS)}")
    return {"id": f"job-{fam}-{n:02d}", "title": rng.choice(spec["titles"]), "company": rng.choice(COMPANIES),
            "department": "", "location": rng.choice(LOCATIONS), "description": desc,
            "url": f"https://example.com/jobs/{fam}-{n:02d}", "family": fam}


def make_resume(fam, spec, rng):
    own = rng.sample(spec["skills"], k=min(len(spec["skills"]), 7))
    noise_fam = rng.choice(spec["adjacent"])
    noise = rng.sample(FAMILIES[noise_fam]["skills"], k=2)
    skills = [phrase_loose(s, rng) for s in own + noise]
    bullets = rng.sample(spec["bullets"], k=4)
    years = rng.randint(1, 6)
    return (f"{rng.choice(['Alex', 'Sam', 'Jordan', 'Taylor', 'Morgan', 'Casey'])} Candidate\n"
            f"Summary: {years} years of experience as a {rng.choice(spec['titles']).lower()}.\n\n"
            f"Experience\n{rng.choice(COMPANIES)} - {rng.choice(spec['titles'])}\n"
            + "\n".join(f"- {b}" for b in bullets)
            + f"\n\nSkills: {', '.join(skills)}\nEducation: B.S. in Computer Science\n")


def main():
    rng = random.Random(SEED)
    jobs = [make_job(f, s, n, rng) for f, s in FAMILIES.items() for n in range(JOBS_PER_FAMILY)]
    rng.shuffle(jobs)
    (ROOT / "data" / "sample_jobs.jsonl").write_text(
        "\n".join(json.dumps({k: v for k, v in j.items() if k != "family"}) for j in jobs) + "\n",
        encoding="utf-8")

    res_dir = ROOT / "data" / "sample_resumes"
    for old in res_dir.glob("*.txt"):
        old.unlink()
    resumes = {}
    for fam, spec in FAMILIES.items():
        for n in range(RESUMES_PER_FAMILY):
            rid = f"resume_{fam}_{n + 1}"
            resumes[rid] = fam
            (res_dir / f"{rid}.txt").write_text(make_resume(fam, spec, rng), encoding="utf-8")

    with open(ROOT / "data" / "qrels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["resume_id", "job_id", "rel"])
        for rid, rfam in resumes.items():
            adj = set(FAMILIES[rfam]["adjacent"]) | {f for f, v in FAMILIES.items() if rfam in v["adjacent"]}
            for j in jobs:
                rel = 2 if j["family"] == rfam else 1 if j["family"] in adj else 0
                if rel:
                    w.writerow([rid, j["id"], rel])
    print(f"wrote {len(jobs)} postings, {len(resumes)} resumes, qrels.csv")


if __name__ == "__main__":
    main()
