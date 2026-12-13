"""Phase 0: list godotengine/godot labels with creation date and issue counts (aggregates only)."""

from triage.ingest.github import GitHubClient

Q = """query($c:String){repository(owner:"godotengine",name:"godot"){labels(first:10,after:$c){
pageInfo{hasNextPage endCursor}nodes{name createdAt issues{totalCount}}}}}"""
c = GitHubClient()
rows, cur = [], None
while True:
    d = c.graphql(Q, {"c": cur})["repository"]["labels"]
    rows += [(n["name"], n["createdAt"][:10], n["issues"]["totalCount"]) for n in d["nodes"]]
    if not d["pageInfo"]["hasNextPage"]:
        break
    cur = d["pageInfo"]["endCursor"]
print(len(rows), "labels")
for name, created, n in sorted(rows, key=lambda r: -r[2]):
    print(f"{n:6d} {created} {name}")
