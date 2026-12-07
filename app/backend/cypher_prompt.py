"""
The text-to-Cypher prompt the Track A backend uses (run 3, step 4e).

The CLI's prompt (query.CYPHER_SYSTEM_PROMPT) is left as it is. This one keeps
its rules 1 to 15 word for word and adds the real schema of the graph:
- the node labels and what they are for;
- the 20 relation types with their direction and the commonest entity types at
  each end, counted on the demo copy on 7 Dec 2026 (371 entities, 476 edges);
- the people in the meetings and the other spellings the graph stores them under;
- the meetings in the live graph, with their dates.
Its examples are 5 of the 6 Gate 1 tuning questions
(results/track_a/tuning_questions.json), never the panel bank or the held-out set.
"""
from query import CYPHER_SYSTEM_PROMPT, GRAPH_SCHEMA

from . import config, meetings

# subject types -> object types, and what the direction means. From
# MATCH (a)-[r:RELATION]->(b) RETURN r.type, a.type, b.type, count(*) on the demo copy.
RELATIONS = [
    ("teaches", "PERSON -> COURSE", "who teaches what"),
    ("heads", "PERSON -> DEPARTMENT or COMMITTEE", "no edges in this graph so far"),
    ("member_of", "PERSON -> COMMITTEE or PROJECT", ""),
    ("assigned_to", "PERSON -> TOPIC, PROJECT or RESOURCE", "the person is the subject: (Pavan)-[assigned_to]->(the task)"),
    ("proposed", "PERSON -> TOPIC or COURSE", "who proposed what"),
    ("approved", "PERSON -> TOPIC, RESOURCE or COURSE", "the approver is the subject"),
    ("rejected", "PERSON -> TOPIC", ""),
    ("postponed", "PERSON -> PROJECT, COURSE or TOPIC", ""),
    ("deadline_for", "PROJECT or PERSON -> DEADLINE", "what or who is due -> the deadline"),
    ("reports_to", "PERSON -> PERSON", ""),
    ("depends_on", "COURSE -> COURSE", ""),
    ("blocked_by", "DEPARTMENT, COURSE or RESOURCE -> TOPIC or POLICY", ""),
    ("discussed", "PERSON -> TOPIC, PROJECT or COURSE", "the broadest relation: a third of all edges"),
    ("decided_on", "PERSON -> TOPIC or POLICY", ""),
    ("scheduled_for", "PERSON, EVENT or COURSE -> EVENT or DEADLINE", ""),
    ("budget_for", "PROJECT or TOPIC -> RESOURCE or TOPIC", "amounts are often entity names, e.g. '2.2 lakhs'"),
    ("supervises", "PERSON -> RESOURCE", ""),
    ("enrolled_in", "PERSON -> COURSE", ""),
    ("part_of", "COURSE or PROJECT -> TOPIC, COURSE or PROJECT", ""),
    ("replaced_by", "COURSE -> COURSE", "the old thing -> what replaced it"),
]

PEOPLE = ["Jayashree", "Pavan", "Meera", "Ramesh", "Keshavan", "Kumar", "Priya", "Chetana"]

EXAMPLES = """EXAMPLES (questions from the Gate 1 tuning set):

Question: What GPU prices were mentioned across all meetings?
Note: prices are often attached to the approver or to an amount node, so OR in the money tokens.
Query: MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'gpu' OR toLower(b.name) CONTAINS 'gpu' OR toLower(a.name) CONTAINS 'workstation' OR toLower(b.name) CONTAINS 'workstation' OR toLower(a.name) CONTAINS 'lakh' OR toLower(b.name) CONTAINS 'lakh' OR toLower(a.name) CONTAINS 'rupee' OR toLower(b.name) CONTAINS 'rupee' RETURN a.name AS entity, r.type AS relation, b.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200

Question: How did Ramesh and Meera resolve the overlap between Applied Deep Learning and the NLP course?
Note: match the topic words; the people come back as the subjects of those rows.
Query: MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'deep learning' OR toLower(b.name) CONTAINS 'deep learning' OR toLower(a.name) CONTAINS 'nlp' OR toLower(b.name) CONTAINS 'nlp' OR toLower(b.name) CONTAINS 'overlap' RETURN a.name AS entity, r.type AS relation, b.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200

Question: What is the assessment scheme of the NLP course?
Query: MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'nlp' OR toLower(b.name) CONTAINS 'nlp' OR toLower(a.name) CONTAINS 'assessment' OR toLower(b.name) CONTAINS 'assessment' OR toLower(b.name) CONTAINS 'percent' RETURN a.name AS entity, r.type AS relation, b.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200

Question: Who handles capstone coordination?
Query: MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'capstone' OR toLower(b.name) CONTAINS 'capstone' OR toLower(b.name) CONTAINS 'coordinat' RETURN a.name AS entity, r.type AS relation, b.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200

Question: How much will the new library cost?
Note: search the subject word as well as the money tokens. Rows about other things are fine; the answering step checks the subject.
Query: MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'library' OR toLower(b.name) CONTAINS 'library' OR toLower(a.name) CONTAINS 'lakh' OR toLower(b.name) CONTAINS 'lakh' OR toLower(a.name) CONTAINS 'rupee' OR toLower(b.name) CONTAINS 'rupee' RETURN a.name AS entity, r.type AS relation, b.name AS related_to, r.source_meeting AS meeting ORDER BY r.stated_at LIMIT 200"""


def schema() -> str:
    """The CLI's schema text plus the real structure of this graph."""
    width = max(len(t) for t, _, _ in RELATIONS)
    rel_lines = "\n".join(f"      {t:<{width}}  {ends}" + (f"   ({note})" if note else "") for t, ends, note in RELATIONS)
    people = []
    for p in PEOPLE:
        alts = config.NAME_VARIANTS_IN_GRAPH.get(p, [])
        people.append(p + (" (also stored as " + ", ".join(f"'{a}'" for a in alts) + ")" if alts else ""))
    dates = meetings.meeting_dates()
    meeting_list = ", ".join(f"{m} ({dates.get(m, '?')})" for m in meetings.meeting_ids())
    return GRAPH_SCHEMA + f"""
REAL STRUCTURE OF THIS GRAPH
- Node labels: every (:Entity) also carries its type as a second label
  (e.g. :Entity:PERSON); filter on e.type, not on labels. (:Chunk) and
  (:Meeting) nodes also exist: NEVER match them. Every answer must come from
  (:Entity)-[:RELATION]->(:Entity) rows, returning both names, r.type and
  r.source_meeting.
- The {len(RELATIONS)} relation types, as (subject)-[:RELATION {{type}}]->(object), with the
  commonest entity types at each end in this graph. The extractor's
  directions are not always tidy, so unless the question names the direction,
  put the keyword on EITHER endpoint of a directed pattern:
{rel_lines}
- People in the meetings (match the lowercased name; match every spelling
  given): {"; ".join(people)}.
- Meetings in the graph (r.source_meeting): {meeting_list}.
"""


def system_prompt() -> str:
    rules = CYPHER_SYSTEM_PROMPT.split("EXAMPLES:")[0]
    return rules.format(schema=schema()) + EXAMPLES
