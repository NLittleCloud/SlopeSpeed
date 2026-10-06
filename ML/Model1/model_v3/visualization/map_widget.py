from __future__ import annotations

import json
from PySide6.QtCore import QUrl
from PySide6.QtWebEngineWidgets import QWebEngineView


class MapWidget(QWebEngineView):
    def __init__(self) -> None:
        super().__init__()
        self._ready = False
        self._pending = None
        self.loadFinished.connect(self._on_loaded)
        self.setHtml(self._html(), QUrl("https://tiles.openfreemap.org/"))

    @staticmethod
    def _html() -> str:
        return """<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://unpkg.com/maplibre-gl@5.12.0/dist/maplibre-gl.css">
<script src="https://unpkg.com/maplibre-gl@5.12.0/dist/maplibre-gl.js"></script>
<style>html,body,#map{height:100%;margin:0}.legend{position:absolute;z-index:3;left:12px;top:12px;background:white;padding:10px;border-radius:5px;font:13px sans-serif;box-shadow:0 1px 5px #777}.sw{display:inline-block;width:22px;height:4px;margin-right:7px;vertical-align:middle}</style></head>
<body><div class="legend"><div><span class="sw" style="background:#4b5563"></span>Known route</div><div><span class="sw" style="background:#2563eb"></span>Ground Truth</div><div><span class="sw" style="background:#f97316"></span>Linear baseline</div><div><span class="sw" style="background:#9333ea"></span>Model v2</div><div><span class="sw" style="background:#16a34a"></span>Model v3</div></div><div id="map"></div>
<script>const map=new maplibregl.Map({container:'map',style:'https://tiles.openfreemap.org/styles/bright',center:[-106,32],zoom:12});map.addControl(new maplibregl.NavigationControl(),'top-right');let loaded=false,pending=null;const colors={before:'#4b5563',after:'#4b5563',ground_truth:'#2563eb',baseline:'#f97316',model_v2:'#9333ea',model_v3:'#16a34a'};
function setRoutes(data){if(!loaded){pending=data;return}let all=[];Object.keys(colors).forEach(name=>{const coords=data[name]||[];all=all.concat(coords);const source='s-'+name,layer='l-'+name,geo={type:'Feature',geometry:{type:'LineString',coordinates:coords}};if(map.getSource(source)){map.getSource(source).setData(geo)}else{map.addSource(source,{type:'geojson',data:geo});map.addLayer({id:layer,type:'line',source:source,layout:{'line-cap':'round','line-join':'round'},paint:{'line-color':colors[name],'line-width':name==='ground_truth'?6:4,'line-opacity':.9}})}});if(all.length){let b=new maplibregl.LngLatBounds(all[0],all[0]);all.forEach(p=>b.extend(p));map.fitBounds(b,{padding:55,maxZoom:18,duration:0})}}
map.on('load',()=>{loaded=true;if(pending){setRoutes(pending);pending=null}});</script></body></html>"""

    def set_routes(self, data: dict) -> None:
        self._pending = data
        self._send()

    def _on_loaded(self, successful: bool) -> None:
        self._ready = successful
        self._send()

    def _send(self) -> None:
        if self._ready and self._pending is not None:
            payload = json.dumps(self._pending, ensure_ascii=False, allow_nan=False)
            self.page().runJavaScript(f"setRoutes({payload});")
            self._pending = None
