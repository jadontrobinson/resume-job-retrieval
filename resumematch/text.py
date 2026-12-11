"""Text utilities: tokenisation and a small skill vocabulary.

The skill vocabulary maps a canonical skill name to the surface phrases people
use for it.  It is used by the extractive explainer (matched / missing skills)
and by the sample-data generator.  The first alias is the "formal" phrase.
"""
from __future__ import annotations

import re
from functools import lru_cache

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*[a-z0-9+#]|[a-z0-9]")

STOPWORDS = frozenset(
    """a an and are as at be by for from has have in is it its of on or that the this to
    was were will with you your our we they their i my me not can able etc using use used
    including include per via within across into over under more most such than then also
    other both each any all new""".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens; keeps things like c++, node.js and ci/cd pieces."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


# canonical skill -> aliases (first alias is the formal phrase)
SKILLS: dict[str, list[str]] = {
    "python": ["python", "pandas scripts", "python 3"],
    "java": ["java", "spring boot", "jvm"],
    "javascript": ["javascript", "js", "es6"],
    "typescript": ["typescript", "ts"],
    "c++": ["c++", "modern c++"],
    "golang": ["golang", "go language"],
    "rust": ["rust"],
    "sql": ["sql", "relational databases", "writing queries", "query writing"],
    "postgres": ["postgresql", "postgres"],
    "mongodb": ["mongodb", "document databases", "nosql"],
    "redis": ["redis", "in-memory caching"],
    "spark": ["apache spark", "spark", "pyspark"],
    "airflow": ["airflow", "workflow orchestration", "orchestrated workflows"],
    "dbt": ["dbt", "analytics engineering"],
    "kafka": ["kafka", "event streaming", "streaming data"],
    "snowflake": ["snowflake", "cloud data warehouse", "bigquery", "redshift"],
    "etl": ["etl", "data pipelines", "batch pipelines", "ingestion pipelines"],
    "data modeling": ["data modeling", "star schema", "dimensional modeling"],
    "aws": ["aws", "amazon web services", "ec2", "s3", "cloud infrastructure"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "docker": ["docker", "containers", "containerization"],
    "kubernetes": ["kubernetes", "k8s", "container orchestration"],
    "terraform": ["terraform", "infrastructure as code", "declarative templates"],
    "ci/cd": ["ci/cd", "continuous integration", "deployment pipelines", "release pipelines"],
    "linux": ["linux", "unix", "shell scripting"],
    "git": ["git", "version control", "github"],
    "monitoring": ["monitoring", "observability", "dashboards and alerts", "prometheus", "grafana"],
    "sre": ["site reliability engineering", "sre", "slos", "on-call"],
    "react": ["react", "react.js", "component-based ui"],
    "css": ["html/css", "css", "responsive design"],
    "graphql": ["graphql"],
    "rest apis": ["rest apis", "restful services", "rest endpoints", "api design"],
    "microservices": ["microservices", "independently deployable services", "service-oriented architecture"],
    "fastapi": ["fastapi", "flask", "django"],
    "testing": ["automated testing", "unit tests", "integration tests", "end-to-end tests", "test automation"],
    "machine learning": ["machine learning", "ml models", "predictive models", "predictive modeling"],
    "deep learning": ["deep learning", "neural networks", "neural nets"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "keras"],
    "scikit-learn": ["scikit-learn", "sklearn", "gradient boosting", "boosted trees", "xgboost"],
    "nlp": ["natural language processing", "nlp", "text mining"],
    "computer vision": ["computer vision", "image recognition"],
    "mlops": ["mlops", "model deployment", "model serving", "models in production", "mlflow", "retraining"],
    "llm": ["large language models", "llm", "llms", "language models", "generative ai", "gpt"],
    "rag": ["retrieval-augmented generation", "rag", "document search with embeddings", "grounded answers"],
    "langchain": ["langchain", "llamaindex"],
    "langgraph": ["langgraph", "multi-step assistants", "agent frameworks"],
    "vector databases": ["vector databases", "faiss", "pinecone", "chroma", "embeddings"],
    "prompt engineering": ["prompt engineering", "prompt design", "prompts"],
    "agentic ai": ["agentic ai", "ai agents", "autonomous workflows", "agents", "automation system"],
    "statistics": ["statistics", "statistical analysis", "hypothesis testing", "regression"],
    "a/b testing": ["a/b testing", "experimentation", "randomized tests", "controlled experiments"],
    "pandas": ["pandas", "numpy", "data wrangling"],
    "forecasting": ["forecasting", "time series", "demand planning"],
    "data visualization": ["data visualization", "visualizations", "reporting dashboards", "visual storytelling"],
    "tableau": ["tableau", "looker"],
    "power bi": ["power bi", "powerbi"],
    "excel": ["excel", "spreadsheets", "google sheets"],
    "stakeholder management": ["stakeholder management", "cross-functional stakeholders", "leadership presentations"],
    "roadmap": ["product roadmap", "roadmap", "product strategy"],
    "agile": ["agile", "scrum", "sprint planning"],
    "jira": ["jira", "backlog grooming", "backlog"],
    "user research": ["user research", "customer interviews", "discovery"],
    "product analytics": ["product analytics", "funnel analysis", "success metrics", "kpis"],
    "figma": ["figma", "design systems", "ui design"],
    "ios": ["ios", "iphone apps", "uikit", "swiftui"],
    "swift": ["swift"],
    "android": ["android", "jetpack compose"],
    "kotlin": ["kotlin"],
    "react native": ["react native", "cross-platform mobile"],
    "penetration testing": ["penetration testing", "pen testing", "ethical hacking", "red teaming"],
    "siem": ["siem", "splunk", "detection rules", "threat detection"],
    "incident response": ["incident response", "incident handling", "postmortems"],
    "iam": ["identity and access management", "iam", "single sign-on", "least-privilege access"],
    "cloud security": ["cloud security", "secure cloud configuration", "security posture"],
    "threat modeling": ["threat modeling", "security architecture review"],
    "vulnerability management": ["vulnerability management", "vulnerability scanning", "dependency scanning"],
    "crm": ["crm", "salesforce", "hubspot"],
    "technical documentation": ["technical documentation", "integration guides", "technical writing"],
}


@lru_cache(maxsize=None)
def _skill_patterns() -> dict[str, re.Pattern]:
    pats = {}
    for canon, aliases in SKILLS.items():
        alts = "|".join(re.escape(a.lower()) for a in sorted(aliases, key=len, reverse=True))
        pats[canon] = re.compile(rf"(?<![a-z0-9+#])(?:{alts})(?![a-z0-9+#])")
    return pats


def extract_skills(text: str) -> set[str]:
    """Canonical skills whose alias appears in ``text``."""
    low = text.lower()
    return {canon for canon, pat in _skill_patterns().items() if pat.search(low)}


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+|•|- ", text)
    return [p.strip() for p in parts if len(p.strip()) > 20]
