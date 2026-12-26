"""Trip records and per-stage traffic metrics shared by all SUMO engines."""
import xml.etree.ElementTree as ET

import numpy as np


def read_trips(tripfile, planned, stops):
    trips = []
    for v in ET.parse(tripfile).getroot().findall('tripinfo'):
        vid = v.attrib['id']
        delay = float(v.attrib['timeLoss'])
        depart_delay = float(v.attrib['departDelay'])
        arrival = float(v.attrib['arrival'])
        trips.append(dict(vehicle_id=vid, planned_depart_s=planned[vid], stage=min(5, int(planned[vid]//900)+1),
                          actual_depart_s=float(v.attrib['depart']), depart_delay_s=depart_delay, arrival_s=arrival,
                          travel_time_s=float(v.attrib['duration']), time_loss_s=delay, system_delay_s=delay+depart_delay,
                          waiting_time_s=float(v.attrib['waitingTime']), stops=stops.get(vid, 0),
                          sumo_waiting_count=int(v.attrib['waitingCount']), completed=arrival >= 0))
    return trips


def traffic_metrics(items, samples):
    def mean(rows, name):
        return float(np.mean([x[name] for x in rows])) if rows else 0.

    result = dict(vehicles=len(items))
    for key, column in [('mean_delay_s', 'system_delay_s'), ('mean_time_loss_s', 'time_loss_s'),
                        ('mean_wait_s', 'waiting_time_s'), ('mean_travel_s', 'travel_time_s'),
                        ('mean_stops', 'stops')]:
        result[key] = mean(items, column)
    for key in ['queue_veh', 'true_queue_veh']:
        result['mean_' + key] = mean(samples, key)
        result['max_' + key] = max((x[key] for x in samples), default=0)
    result['max_outside_detector_queue_veh'] = max((x['outside_detector_queue_veh'] for x in samples), default=0)
    result['mean_lane_queue_m'] = mean(samples, 'mean_lane_queue_m')
    result['max_lane_queue_m'] = max((x['max_lane_queue_m'] for x in samples), default=0)
    return result


def summarize_traffic(trips, series, horizon, method, seed):
    """Vehicle cohorts follow planned departures; queues follow observation time."""
    completed = [trip for trip in trips if trip['completed']]
    overall = traffic_metrics(completed, [row for row in series if row['time'] <= horizon])
    stages = []
    for k in range(1, 6):
        stage = traffic_metrics([row for row in completed if row['stage'] == k],
                                [row for row in series if (k - 1) * 900 < row['time'] <= k * 900])
        stage.update(method=method, seed=seed, stage=k)
        stages.append(stage)
    return overall, stages
