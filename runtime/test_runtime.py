from runtime.route import prepare_route
from runtime.dem import enrich_with_cop30
from runtime.slope_predictor import RuntimeSlopePredictor, add_measured_profile_from_dem_for_demo

# Temporary example. Replace with your real route polyline.
TEST_ROUTE=[(55.7558,37.6173),(55.7600,37.6300),(55.7650,37.6450),
            (55.7700,37.6600),(55.7750,37.6750),(55.7800,37.6900)]

def main():
    route=prepare_route(TEST_ROUTE,10.0)
    print("Route points:",len(route))
    print("Route length, m:",round(float(route.distance_m.iloc[-1]),1))
    if len(route)<150: raise RuntimeError("Route too short")
    route=enrich_with_cop30(route)
    print("DEM coverage:",f"{route.z_dem.notna().mean()*100:.2f}%")
    route=add_measured_profile_from_dem_for_demo(route)
    current_index = 60
    result = RuntimeSlopePredictor().predict(
        route,
        current_index=current_index
    )
    print("Current elevation:",round(float(route.iloc[current_index].z), 2),"m")
    print("Prediction points:",len(result.prediction))
    print("Prediction horizon:",round(float(result.horizon_m),1),"m")
    print("Predicted slope30 first 10:",result.prediction[:10])

if __name__=="__main__":
    main()
