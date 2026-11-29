"""Build a reproducible, offline road graph. Not used by the application.

Requires networkx for preparation only (already bundled with torch).
Road endpoints may join another road within 25 m; junction connectors are
explicitly retained. No web services or external routing engines are used.
"""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Data/evaluation/model1_elp/test_road_points.parquet"
OUTPUT = Path(__file__).resolve().parent / "data"


def build_graph():
    data = pd.read_parquet(SOURCE).sort_values(["road_id", "point_id"]).reset_index(drop=True)
    cols = ["x", "y", "z", "lat", "lon", "distance_m"]
    # Keep complete roads only; do not bridge missing elevation or geometry.
    valid = data[cols].notna().all(axis=1).groupby(data.road_id).all()
    data = data[data.road_id.isin(valid[valid].index)].reset_index(drop=True)
    roads = {int(k): v.index.to_numpy() for k, v in data.groupby("road_id", sort=True) if len(v) > 1}
    xy = data[["x", "y"]].to_numpy(float)
    ids = data.road_id.to_numpy()
    tree = cKDTree(xy)
    cuts = {rid: {int(idx[0]), int(idx[-1])} for rid, idx in roads.items()}
    links = set()
    for rid, idx in roads.items():
        for endpoint in (int(idx[0]), int(idx[-1])):
            neighbors = tree.query_ball_point(xy[endpoint], 25.0)
            by_road = {}
            for other in neighbors:
                other_road = int(ids[other])
                if other_road == rid or other_road not in roads:
                    continue
                gap = float(np.linalg.norm(xy[endpoint] - xy[other]))
                if other_road not in by_road or gap < by_road[other_road][0]:
                    by_road[other_road] = (gap, other)
            for other_road, (_, other) in by_road.items():
                cuts[other_road].add(int(other))
                links.add(tuple(sorted((endpoint, int(other)))))
    graph = nx.Graph()
    for rid, points in cuts.items():
        ordered = sorted(points)
        for a, b in zip(ordered[:-1], ordered[1:]):
            length = float(data.at[b, "distance_m"] - data.at[a, "distance_m"])
            if length > 0:
                graph.add_edge(a, b, weight=length, road_id=rid, connector=False)
    for a, b in sorted(links):
        graph.add_edge(a, b, weight=max(float(np.linalg.norm(xy[a] - xy[b])), .01),
                       road_id=-1, connector=True)
    return data, roads, graph


def main():
    data, roads, graph = build_graph()
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    print("Complete points:", len(data), "roads:", len(roads), "graph:", graph.number_of_nodes(), graph.number_of_edges())
    print("Largest components:", [len(c) for c in components[:8]])
    # Same geographic endpoints for every candidate. The long north/south
    # corridor in ELP contains several actual detours in the source geometry.
    start = int(roads[22567][0])
    end = int(roads[22557][-1])
    print("Anchors:", start, end, "connected:", nx.has_path(graph, start, end))
    # Penalise already used road portions to avoid enumerating thousands of
    # near-identical paths through tiny junction triangles.
    search = graph.copy()
    paths = []
    for _ in range(35):
        path = nx.shortest_path(search, start, end, weight="weight")
        paths.append(path)
        for a, b in zip(path[:-1], path[1:]):
            if not graph[a][b]["connector"]:
                search[a][b]["weight"] += graph[a][b]["weight"] * .8
    candidates = []
    for path in paths:
        length = sum(graph[a][b]["weight"] for a, b in zip(path[:-1], path[1:]))
        road_set = {graph[a][b]["road_id"] for a,b in zip(path[:-1], path[1:]) if not graph[a][b]["connector"]}
        if not candidates or all(len(road_set ^ old[2]) >= 2 for old in candidates):
            candidates.append((path, length, road_set))
        if len(candidates) == 5:
            break
    print("Candidates:", [(round(length/1000, 2), sorted(roads_used)) for _, length, roads_used in candidates])
    if len(candidates) != 5:
        raise RuntimeError("Could not find five sufficiently different routes")
    candidates.sort(key=lambda item: item[1])
    OUTPUT.mkdir(exist_ok=True)
    manifest = {"source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
                "source_rows": len(data), "road_count": len(roads),
                "junction_tolerance_m": 25,
                "start": data.loc[start, ["lat", "lon"]].astype(float).to_dict(),
                "end": data.loc[end, ["lat", "lon"]].astype(float).to_dict(),
                "routes": []}
    for number, (path, _, _) in enumerate(candidates, 1):
        frames = []
        for a, b in zip(path[:-1], path[1:]):
            edge = graph[a][b]
            indices = [a, b] if edge["connector"] else list(range(min(a,b), max(a,b)+1))[::1 if b>a else -1]
            part = data.loc[indices, ["road_id", "point_id", "distance_m", "lat", "lon", "x", "y", "z"]].copy()
            part = part.rename(columns={"distance_m": "source_distance_m"})
            part["connector"] = edge["connector"]
            frames.append(part)
        route = pd.concat(frames, ignore_index=True)
        xyz = route[["x", "y", "z"]].to_numpy(float)
        ds = np.linalg.norm(np.diff(xyz[:,:2], axis=0), axis=1)
        route = route.loc[np.r_[True, ds > .001]].reset_index(drop=True)
        ds = np.linalg.norm(np.diff(route[["x", "y"]].to_numpy(float), axis=0), axis=1)
        route["distance_m"] = np.r_[0., ds.cumsum()]
        # Conditional charges are assigned to physical source road IDs,
        # consistently for all routes that share those roads.
        route["toll_rub_km"] = 0.
        route.loc[(route.road_id == 22567) & route.source_distance_m.between(5000, 30000), "toll_rub_km"] = 80.
        route.loc[(route.road_id == 22557) & route.source_distance_m.between(10000, 35000), "toll_rub_km"] = 120.
        route.loc[route.connector, "toll_rub_km"] = 0.
        route.to_parquet(OUTPUT / f"route_{number}.parquet", index=False)
        road_ids = list(dict.fromkeys(int(x) for x in route.road_id))
        manifest["routes"].append({"id": number, "name": f"Маршрут {number}",
            "file": f"route_{number}.parquet", "road_ids": road_ids,
            "length_km": float(route.distance_m.iloc[-1]/1000),
            "points": len(route), "ascent_m": float(np.maximum(np.diff(route.z.to_numpy(float)), 0).sum()),
            "max_step_m": float(ds.max()),
            "connector_km": float(np.sum(ds[route.connector.to_numpy()[1:]])/1000)})
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
