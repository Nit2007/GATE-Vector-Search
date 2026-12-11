
#!/usr/bin/env python3
"""In-process runner for expanded GATE CSE retrieval evaluation.
124 queries: 24 original + 100 additional.
Compares BM25, local/Gemini vectors, and both hybrid engines.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import search_fts
import search_hybrid


# Format: (query_type, search_query, relevance_regex)
ORIGINAL_TESTS = [
    ("keyword", "TLB effective memory access time", r"\bTLB\b|translation look"),
    ("keyword", "B+ tree order of node", r"B\+.?tree"),
    ("keyword", "LR(1) parser conflicts", r"LR ?\(1\)|LALR|\bSLR\b"),
    ("keyword", "pumping lemma regular language", r"regular language"),
    ("paraphrase", "processes waiting on each other forever", r"deadlock"),
    ("paraphrase", "splitting one big network into smaller address blocks", r"subnet|CIDR"),
    ("paraphrase", "removing redundancy from relational tables", r"normal form|BCNF|\b[23]NF\b|normali[sz]"),
    ("paraphrase", "small fast storage between processor and main memory", r"\bcache"),
    ("scenario", "two threads update a shared counter and the final value is wrong", r"semaphore|mutex|critical section|race condition|synchroni"),
    ("scenario", "sender must resend only the single lost frame", r"selective repeat|sliding window|\bARQ\b"),
    ("scenario", "computer spends more time swapping than doing work", r"thrashing|page fault|page replacement|working set|demand paging"),
    ("scenario", "cheapest way to connect all cities with cables", r"spanning tree|Kruskal|\bPrim"),
    ("synonym", "last in first out container", r"\bstack"),
    ("synonym", "mutual blocking avoidance by safe state check", r"deadlock|banker"),
    ("synonym", "instruction overlap delays from data dependence", r"pipelin|hazard"),
    ("synonym", "machine that recognizes balanced brackets", r"pushdown|context.free|\bPDA\b|\bCFL\b"),
    ("typo", "dedlock preventon", r"deadlock"),
    ("typo", "dijkstra shortst path algoritm", r"Dijkstra|shortest path"),
    ("typo", "congeston windw slow strt", r"congestion|slow.start"),
    ("typo", "eigen valus of matirx", r"eigen"),
    ("question", "why can quicksort become slow on sorted input", r"quick.?sort"),
    ("question", "how does a computer find the hardware address from an IP", r"\bARP\b|Address Resolution"),
    ("question", "when is a schedule safe to reorder without changing results", r"serializ|conflict equivalen|view equivalen"),
    ("question", "what is the chance of an event given another happened", r"conditional probab|Bayes|probability"),
]


EXTRA_TESTS = [

    # ============================================================
    # KEYWORD: 20 queries
    # ============================================================

    ("keyword", "Dijkstra algorithm negative edge weights", r"Dijkstra|negative weight"),
    ("keyword", "Bellman Ford shortest path", r"Bellman.?Ford"),
    ("keyword", "Floyd Warshall all pairs shortest path", r"Floyd.?Warshall"),
    ("keyword", "topological sorting directed acyclic graph", r"topological sort|DAG"),
    ("keyword", "strongly connected components Kosaraju Tarjan", r"strongly connected|Kosaraju|Tarjan"),
    ("keyword", "minimum spanning tree Kruskal Prim", r"minimum spanning|Kruskal|\bPrim"),
    ("keyword", "amortized analysis aggregate method", r"amortized|aggregate method"),
    ("keyword", "AVL tree balance factor rotations", r"AVL|balance factor|rotation"),
    ("keyword", "red black tree properties", r"red.?black tree"),
    ("keyword", "hashing linear probing quadratic probing", r"linear probing|quadratic probing|hash"),
    ("keyword", "KMP string matching prefix function", r"KMP|Knuth|prefix function"),
    ("keyword", "Rabin Karp pattern matching", r"Rabin.?Karp"),
    ("keyword", "master theorem recurrence relation", r"Master theorem|recurrence"),
    ("keyword", "heap sort time complexity", r"heap.?sort|heap"),
    ("keyword", "BFS DFS graph traversal complexity", r"\bBFS\b|\bDFS\b|breadth.first|depth.first"),
    ("keyword", "two phase locking protocol DBMS", r"two.phase locking|2PL"),
    ("keyword", "BCNF decomposition lossless join", r"BCNF|lossless"),
    ("keyword", "TCP three way handshake", r"three.way handshake|TCP"),
    ("keyword", "virtual memory page replacement LRU FIFO", r"LRU|FIFO|page replacement"),
    ("keyword", "IEEE floating point representation", r"IEEE|floating.point"),

    # ============================================================
    # PARAPHRASE: 20 queries
    # ============================================================

    ("paraphrase", "finding the longest path without repeating any vertex in a tree", r"diameter|longest path|tree"),
    ("paraphrase", "checking whether a graph can be divided into two groups with no internal edges", r"bipartite|two.color"),
    ("paraphrase", "finding the number of ways to arrange objects when some must stay together", r"permutation|combination|arrangement"),
    ("paraphrase", "determining whether a Boolean expression is always true", r"tautology|Boolean"),
    ("paraphrase", "a relation where every element is related to itself and the relation reverses", r"reflexive|symmetric|equivalence"),
    ("paraphrase", "finding a basis that spans a vector space", r"basis|span|linear independent"),
    ("paraphrase", "the number of independent solutions of a system of linear equations", r"rank|nullity|linear equation"),
    ("paraphrase", "converting a decimal number into binary using repeated division", r"binary|number system|decimal"),
    ("paraphrase", "the smallest number of bits required to represent a set of states", r"bits|log|state"),
    ("paraphrase", "finding the output of a combinational circuit for given inputs", r"combinational|logic circuit|Boolean"),
    ("paraphrase", "a processor instruction that uses the result of an earlier instruction before it is ready", r"data hazard|pipeline|hazard"),
    ("paraphrase", "memory locations arranged in a hierarchy based on speed and cost", r"memory hierarchy|cache|memory"),
    ("paraphrase", "finding how many disk head movements are needed to serve requests", r"disk scheduling|SCAN|FCFS|SSTF"),
    ("paraphrase", "a database transaction should either finish completely or have no effect", r"atomicity|ACID|transaction"),
    ("paraphrase", "finding attributes that uniquely identify a row in a table", r"candidate key|primary key|superkey"),
    ("paraphrase", "a grammar that generates strings with properly nested parentheses", r"context.free|pushdown|grammar"),
    ("paraphrase", "determining whether a language can be recognized by a finite automaton", r"regular language|finite automaton|DFA|NFA"),
    ("paraphrase", "the maximum data rate that a communication channel can support", r"Shannon|Nyquist|bandwidth|capacity"),
    ("paraphrase", "finding the probability of two independent events occurring together", r"independent|probability"),
    ("paraphrase", "the average number of comparisons required by binary search", r"binary search|logarith"),

    # ============================================================
    # SCENARIO: 20 queries
    # ============================================================

    ("scenario", "a graph has an edge whose removal disconnects the graph", r"bridge|cut.edge|articulation"),
    ("scenario", "a graph contains a cycle and every vertex has even degree", r"Euler|Eulerian"),
    ("scenario", "a directed graph has no way to reach a previously visited vertex", r"DAG|topological|cycle"),
    ("scenario", "a program repeatedly calls itself with smaller inputs", r"recursion|recursive"),
    ("scenario", "a sorted array is searched by repeatedly discarding half the remaining elements", r"binary search"),
    ("scenario", "a hash table becomes crowded and multiple keys map to the same slot", r"collision|hash"),
    ("scenario", "a process requests a resource but must wait until another process releases it", r"deadlock|semaphore|resource"),
    ("scenario", "a process is suspended because its required page is not currently in RAM", r"page fault|virtual memory"),
    ("scenario", "a CPU switches between processes after a fixed time interval", r"round.robin|time quantum|scheduling"),
    ("scenario", "a process enters a critical section and other processes must wait", r"critical section|mutual exclusion|semaphore"),
    ("scenario", "two transactions read the same data and then overwrite each other's updates", r"lost update|serializ|concurrency"),
    ("scenario", "a database query uses an index instead of scanning every row", r"index|B.tree|B\+"),
    ("scenario", "a server receives packets faster than it can process them", r"congestion|flow control"),
    ("scenario", "a receiver acknowledges every packet but one packet gets lost", r"ARQ|retransmission|TCP"),
    ("scenario", "a router chooses the next hop based on the longest matching network prefix", r"longest prefix|CIDR|routing"),
    ("scenario", "a compiler replaces repeated expressions with a single computation", r"common subexpression|optimization"),
    ("scenario", "a compiler identifies variables that will never be used again", r"liveness|dead code|live variable"),
    ("scenario", "a finite automaton has multiple possible transitions for one input symbol", r"NFA|nondeterministic"),
    ("scenario", "a circuit adds two binary numbers and produces a carry bit", r"full adder|half adder|carry"),
    ("scenario", "a matrix has linearly dependent rows and cannot be inverted", r"singular|determinant|rank"),

    # ============================================================
    # SYNONYM: 15 queries
    # ============================================================

    ("synonym", "first in first out waiting line", r"\bqueue\b"),
    ("synonym", "a tree where every internal node has exactly two children", r"full binary|binary tree"),
    ("synonym", "the number of edges on the longest root to leaf path", r"height|depth"),
    ("synonym", "a vertex that connects two otherwise separate parts of a graph", r"articulation|cut.vertex|bridge"),
    ("synonym", "a collection of disjoint connected components maintained with union and find", r"disjoint.set|union.find|DSU"),
    ("synonym", "a function that maps keys to table positions", r"hash function|hash table"),
    ("synonym", "the number of times an algorithm executes relative to input size", r"time complexity|asymptotic"),
    ("synonym", "the amount of extra storage an algorithm consumes", r"space complexity|auxiliary space"),
    ("synonym", "a database field that references a key in another table", r"foreign key|referential integrity"),
    ("synonym", "a relation with no repeating groups and atomic attributes", r"1NF|first normal form|normalization"),
    ("synonym", "the smallest automaton equivalent to a given finite automaton", r"minimiz|DFA"),
    ("synonym", "a grammar in which the left side of every production is one nonterminal", r"context.free grammar|CFG"),
    ("synonym", "the delay between sending a packet and receiving its response", r"round.trip|RTT|latency"),
    ("synonym", "the maximum number of bits transmitted per unit time", r"bit rate|data rate|bandwidth"),
    ("synonym", "the arithmetic remainder after integer division", r"modulo|modular arithmetic|remainder"),

    # ============================================================
    # TYPO: 10 queries
    # ============================================================

    ("typo", "topologcal sortng algorithim", r"topological"),
    ("typo", "minimun spannning tree kruskals", r"minimum spanning|Kruskal"),
    ("typo", "amortizd time complxity", r"amortized"),
    ("typo", "binarry serch time complxity", r"binary search"),
    ("typo", "virtul memmory page fualt", r"virtual memory|page fault"),
    ("typo", "serializabilty of transctions", r"serializ"),
    ("typo", "normlization of relatonal databse", r"normaliz|BCNF|normal form"),
    ("typo", "contex free grammer push down automata", r"context.free|pushdown"),
    ("typo", "subnet mask ip adress routng", r"subnet|IP address|routing"),
    ("typo", "pipline data hazrd forwarding", r"pipeline|hazard|forwarding"),

    # ============================================================
    # QUESTION: 15 queries
    # ============================================================

    ("question", "how many edges does a tree with n vertices contain", r"tree|edges|vertices"),
    ("question", "what is the maximum number of nodes at level k of a binary tree", r"binary tree|2\^|level"),
    ("question", "how can we detect a negative weight cycle in a graph", r"Bellman|negative cycle"),
    ("question", "which traversal of a binary search tree produces sorted order", r"inorder|binary search tree"),
    ("question", "why does a greedy algorithm fail to find an optimal answer in some problems", r"greedy|optimal|counterexample"),
    ("question", "what is the relationship between a matrix determinant and invertibility", r"determinant|invertible|singular"),
    ("question", "how many edges are present in a complete undirected graph", r"complete graph|n.?1|edges"),
    ("question", "what conditions must a relation satisfy to be an equivalence relation", r"reflexive|symmetric|transitive"),
    ("question", "how does a write through cache differ from a write back cache", r"write.through|write.back|cache"),
    ("question", "what happens when a page replacement algorithm removes a frequently used page", r"page replacement|LRU|FIFO"),
    ("question", "how does normalization reduce update anomalies in relational databases", r"normaliz|update anomal|BCNF|normal form"),
    ("question", "what is the difference between deadlock prevention and deadlock avoidance", r"deadlock|prevention|avoidance"),
    ("question", "how does a compiler determine which variables are live at a program point", r"liveness|live variable"),
    ("question", "what makes a language non regular and how can it be proved", r"non.regular|pumping lemma|regular language"),
    ("question", "how does the sliding window protocol improve network throughput", r"sliding window|ARQ|window"),
]


TESTS = ORIGINAL_TESTS + EXTRA_TESTS


ENGINES = [
    ("bm25", lambda q: search_fts.search(q, limit=5)),
    ("vec_local", lambda q: search_hybrid.vector_search(q, backend="local", limit=5)),
    ("vec_gemini", lambda q: search_hybrid.vector_search(q, backend="gemini", limit=5)),
    ("hybrid_local", lambda q: search_hybrid.hybrid_search(q, backend="local", limit=5)),
    ("hybrid_gemini", lambda q: search_hybrid.hybrid_search(q, backend="gemini", limit=5)),
]


def load_records() -> dict[str, str]:
    path = Path("clean_questions.jsonl")

    return {
        record["uid"]: record["embed_text"]
        for record in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def evaluate() -> list[dict]:
    records = load_records()
    results = []

    # Load local model once.
    search_hybrid._get_local_encoder()

    total = len(TESTS)

    for idx, (qtype, query, pattern) in enumerate(TESTS, 1):
        rx = re.compile(pattern, re.I)

        print(f"[{idx}/{total}] [{qtype}] {query}")

        for name, fn in ENGINES:
            err = 0

            try:
                hits = fn(query)[:5]
            except Exception as e:
                print(f"  {name} failed: {e}")
                hits, err = [], 1

            rank = 0

            for i, hit in enumerate(hits):
                text = records.get(hit["uid"], "")

                if rx.search(text):
                    rank = i + 1
                    break

            results.append({
                "E": name,
                "T": qtype,
                "Q": query,
                "Rank": rank,
                "H1": int(rank == 1),
                "H5": int(rank > 0),
                "RR": 1.0 / rank if rank else 0.0,
                "N": len(hits),
                "Err": err,
            })

    return results


def print_overall(results: list[dict]) -> None:
    print("\n=== OVERALL RESULTS ===")

    print(
        f"{'Engine':<15} {'Hit@1':>8} {'Hit@5':>8} "
        f"{'MRR@5':>8} {'AvgHits':>9} {'Errors':>8}"
    )

    for name, _ in ENGINES:
        rows = [r for r in results if r["E"] == name]
        n = len(rows)

        if not n:
            continue

        print(
            f"{name:<15} "
            f"{sum(r['H1'] for r in rows)/n:>7.1%} "
            f"{sum(r['H5'] for r in rows)/n:>7.1%} "
            f"{sum(r['RR'] for r in rows)/n:>8.3f} "
            f"{sum(r['N'] for r in rows)/n:>9.1f} "
            f"{sum(r['Err'] for r in rows):>8d}"
        )


def print_by_type(results: list[dict]) -> None:
    print("\n=== MRR@5 BY QUERY TYPE ===")

    types = list(dict.fromkeys(t for t, _, _ in TESTS))

    print(
        f"{'Type':<12} "
        + " ".join(f"{name:>14}" for name, _ in ENGINES)
    )

    for qtype in types:
        values = []

        for name, _ in ENGINES:
            rows = [
                r for r in results
                if r["E"] == name and r["T"] == qtype
            ]

            if rows:
                score = sum(r["RR"] for r in rows) / len(rows)
                values.append(f"{score:>14.3f}")
            else:
                values.append(f"{'N/A':>14}")

        print(f"{qtype:<12} " + " ".join(values))


def print_failed_queries(results: list[dict]) -> None:
    print("\n=== ZERO-HIT QUERIES ===")

    for name, _ in ENGINES:
        rows = [
            r for r in results
            if r["E"] == name and r["H5"] == 0
        ]

        print(f"\n{name}: {len(rows)} zero-hit queries")

        for r in rows:
            print(f"  [{r['T']}] {r['Q']}")


def save_results(results: list[dict], elapsed: float) -> None:
    output = {
        "total_queries": len(TESTS),
        "original_queries": len(ORIGINAL_TESTS),
        "additional_queries": len(EXTRA_TESTS),
        "elapsed_seconds": round(elapsed, 2),
        "results": results,
    }

    Path("hard_eval_results.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nSaved detailed results to hard_eval_results.json")


def main() -> None:
    start = time.time()

    print("=" * 65)
    print("GATE CSE RETRIEVAL EVALUATION")
    print("=" * 65)
    print(f"Original queries : {len(ORIGINAL_TESTS)}")
    print(f"Additional queries: {len(EXTRA_TESTS)}")
    print(f"Total queries    : {len(TESTS)}")
    print(f"Engines          : {len(ENGINES)}")
    print(f"Total retrievals : {len(TESTS) * len(ENGINES)}")
    print("=" * 65)

    results = evaluate()

    elapsed = time.time() - start

    print(f"\nCompleted in {elapsed:.1f} seconds")

    print_overall(results)
    print_by_type(results)
    print_failed_queries(results)

    save_results(results, elapsed)


if __name__ == "__main__":
    main()
