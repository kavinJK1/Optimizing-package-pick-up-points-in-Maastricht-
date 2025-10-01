import pandas as pd
import numpy as np
import random
import pickle
import time
import os
import networkx as nx
from sklearn.cluster import KMeans
import logging
from concurrent.futures import ThreadPoolExecutor
from demand_models import import_prepare_data, assign_cbs_squares_to_service_points, create_interaction_features, \
    aggregate_demographic_data, feature_engineering
import matplotlib.pyplot as plt

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

# Constants
FIXED_COST_PER_SERVICE_POINT = 75000
COST_PER_PARCEL_PER_DAY = 0.10
DELIVERY_COST_PER_KM = 0.50
MAX_BOUNCE_RATE = 0.01
MAX_BOUNCE_RATE_PER_SERVICE_POINT = 0.02
NUM_GENERATIONS = 200
INITIAL_POPULATION_SIZE = 50
INITIAL_MUTATION_RATE = 0.10
FINAL_MUTATION_RATE = 0.01
TOURNAMENT_SIZE = 5
ELITISM_SIZE = 5
NUM_CLUSTERS_PER_SQUARE = 5
PENALTY_BOUNCE_RATE = 100000
PENALTY_BOUNCE_RATE_PER_SERVICE_POINT = 50000

# Load Random Forest models
with open('best_rf_pickup.pkl', 'rb') as f:
    model_pickup = pickle.load(f)
with open('best_rf_delivery.pkl', 'rb') as f:
    model_delivery = pickle.load(f)

# Load and prepare data
file_path = 'data.xlsx'
data = import_prepare_data(file_path)
nodes = data['Nodes']
cbs_squares = data['CBS Squares']
service_points = data['Service Point Locations']
edges = data['Edges']
pickups_matrix = data['Service Point Parcels Picked Up']

# Convert pickup matrix to a dictionary for easier access
pickups_dict = pickups_matrix.to_dict(orient='list')


def load_cache(file_name, recompute_func):
    if os.path.exists(file_name):
        with open(file_name, 'rb') as f:
            return pickle.load(f)
    else:
        data = recompute_func()
        with open(file_name, 'wb') as f:
            pickle.dump(data, f)
        return data


def create_graph(nodes, edges):
    G = nx.Graph()
    for index, row in nodes.iterrows():
        G.add_node(row['NODE ID'], pos=(row['X'], row['Y']))
    for index, row in edges.iterrows():
        G.add_edge(row['V1'], row['V2'], weight=row['DIST'])
    return G


def select_representative_nodes(square_nodes, num_clusters):
    if len(square_nodes) <= num_clusters:
        return square_nodes
    coordinates = np.array([nodes[nodes['NODE ID'] == node_id][['X', 'Y']].values[0] for node_id in square_nodes])
    kmeans = KMeans(n_clusters=num_clusters)
    kmeans.fit(coordinates)
    cluster_centers = kmeans.cluster_centers_
    representative_nodes = []
    for center in cluster_centers:
        nearest_node_id = square_nodes[np.argmin(np.sum((coordinates - center) ** 2, axis=1))]
        representative_nodes.append(nearest_node_id)
    return representative_nodes


def precompute_representative_nodes():
    logging.info("Precomputing representative nodes...")
    representative_nodes_dict = {}
    for square_id in cbs_squares['Square']:
        square_nodes = nodes[nodes['SQUARE'] == square_id]['NODE ID'].tolist()
        representative_nodes = select_representative_nodes(square_nodes, NUM_CLUSTERS_PER_SQUARE)
        representative_nodes_dict[square_id] = representative_nodes
    logging.info("Finished precomputing representative nodes.")
    return representative_nodes_dict


G = load_cache('graph.pkl', lambda: create_graph(nodes, edges))
all_pairs_shortest_path_length = load_cache('distances.pkl',
                                            lambda: dict(nx.all_pairs_dijkstra_path_length(G, weight='weight')))
representative_nodes_dict = load_cache('representative_nodes.pkl', precompute_representative_nodes)


def preprocess_data_for_service_points(service_points):
    new_service_points = pd.DataFrame(service_points)
    cbs_squares_new = assign_cbs_squares_to_service_points(cbs_squares, new_service_points)
    cbs_squares_new = create_interaction_features(cbs_squares_new)
    aggregated_cbs_squares_new = aggregate_demographic_data(cbs_squares_new)
    processed_data_new, deliveries_long_new, pickups_long_new = feature_engineering(data, aggregated_cbs_squares_new)
    processed_data_daily_new = pd.merge(deliveries_long_new[['Date', 'DayOfWeek', 'Location ID']], processed_data_new,
                                        left_on='Location ID', right_on='Location ID', how='left')
    return processed_data_daily_new, deliveries_long_new, pickups_long_new


def predict_demand_vectorized(processed_data_daily, model_pickup, model_delivery):
    features_pickup = ['Population_x', 'Male', 'Mean_Age', 'Two-parent households', 'Rental %',
                       'Distance nearest supermarket in km', 'Male_to_Female_Ratio', 'Vacant_Houses_per_Households',
                       'Age_Group_Ratio_45_plus', 'DayOfWeek']
    features_delivery = ['Population_x', 'Male', 'Female', 'Multi-person households w/o kids', 'Two-parent households',
                         'Houses', 'Home ownership %', 'Avg. home value k€', 'Percentage high income households',
                         'DayOfWeek']
    predicted_pickups = model_pickup.predict(processed_data_daily[features_pickup])
    predicted_deliveries = model_delivery.predict(processed_data_daily[features_delivery])
    return predicted_pickups, predicted_deliveries


def calculate_delivery_cost_vectorized(service_points, representative_nodes_dict, cbs_squares, predicted_deliveries):
    total_delivery_cost = 0
    for sp in service_points:
        sp_node_id = sp['Location ID']
        assigned_squares = cbs_squares[cbs_squares['Service Point ID'] == sp_node_id]['Square'].tolist()
        for square_id in assigned_squares:
            rep_nodes = representative_nodes_dict[square_id]
            dists = np.array([all_pairs_shortest_path_length[sp_node_id][node_id] for node_id in rep_nodes])
            daily_deliveries = predicted_deliveries[assigned_squares.index(square_id)]
            pickup_ratios = np.where(dists <= 200, 0.8, np.where(dists >= 2000, 0.0, 0.8 * (2000 - dists) / 1800))
            delivery_ratios = 1 - pickup_ratios
            adjusted_deliveries = daily_deliveries * delivery_ratios
            total_delivery_cost += np.sum(dists * adjusted_deliveries * (DELIVERY_COST_PER_KM / 1000))
    return total_delivery_cost


def calculate_bounce_rates(service_points, data, predicted_pickups):
    total_bounced_parcels = 0
    total_parcels = 0
    penalty = 0

    for idx, sp in enumerate(service_points):
        location_id = sp['Location ID']
        if location_id in pickups_dict:
            daily_pickups_sp = pickups_dict[location_id]
        else:
            daily_pickups_sp = predicted_pickups

        yearly_bounced_parcels = 0
        yearly_total_parcels = 0

        for daily_pickups in daily_pickups_sp:
            if daily_pickups == 0:
                continue
            yearly_total_parcels += daily_pickups
            if daily_pickups > sp['Capacity']:
                yearly_bounced_parcels += daily_pickups - sp['Capacity']

        if yearly_total_parcels > 0:
            bounce_rate = yearly_bounced_parcels / yearly_total_parcels
            if bounce_rate > MAX_BOUNCE_RATE_PER_SERVICE_POINT:
                penalty += PENALTY_BOUNCE_RATE_PER_SERVICE_POINT
        total_bounced_parcels += yearly_bounced_parcels
        total_parcels += yearly_total_parcels

    city_wide_bounce_rate = total_bounced_parcels / total_parcels if total_parcels > 0 else 0
    if city_wide_bounce_rate > MAX_BOUNCE_RATE:
        penalty += PENALTY_BOUNCE_RATE

    return penalty, city_wide_bounce_rate


def fitness(service_points, data, model_pickup, model_delivery, mode="optimal"):
    try:
        predicted_pickups, predicted_deliveries = preprocess_and_predict(service_points)
        total_cost, operational_cost = calculate_total_cost(service_points, predicted_pickups, predicted_deliveries,
                                                            mode)
        penalty, bounce_rates = calculate_bounce_rates(service_points, data, predicted_pickups)

        total_cost += penalty
        operational_cost += penalty

        fixed_cost = FIXED_COST_PER_SERVICE_POINT * len(service_points)
        total_cost += fixed_cost

        return total_cost, operational_cost, bounce_rates
    except Exception as e:
        logging.error(f"Error in fitness evaluation: {e}")
        return float('inf'), float('inf'), []


def preprocess_and_predict(service_points):
    processed_data_daily, deliveries_long, pickups_long = preprocess_data_for_service_points(service_points)
    predicted_pickups, predicted_deliveries = predict_demand_vectorized(processed_data_daily, model_pickup,
                                                                        model_delivery)
    return predicted_pickups, predicted_deliveries


def calculate_total_cost(service_points, predicted_pickups, predicted_deliveries, mode):
    delivery_cost = calculate_delivery_cost_vectorized(service_points, representative_nodes_dict, cbs_squares,
                                                       predicted_deliveries)
    if mode == "optimal":
        fixed_cost = FIXED_COST_PER_SERVICE_POINT * len(service_points)
    else:
        fixed_cost = sum(FIXED_COST_PER_SERVICE_POINT for sp in service_points if sp['New'])

    capacity_cost = sum(sp['Capacity'] for sp in service_points) * COST_PER_PARCEL_PER_DAY
    total_cost = delivery_cost + fixed_cost + capacity_cost
    operational_cost = delivery_cost + capacity_cost
    return total_cost, operational_cost


def create_initial_population(data, mode="optimal"):
    all_node_ids = data['Nodes']['NODE ID'].tolist()

    if mode == "optimal":
        population = []
        for _ in range(INITIAL_POPULATION_SIZE):
            num_service_points = random.randint(20, 35)
            selected_nodes = random.sample(all_node_ids, num_service_points)
            service_points = []
            for node_id in selected_nodes:
                node = data['Nodes'][data['Nodes']['NODE ID'] == node_id].iloc[0]
                service_points.append({
                    'Location ID': node_id,
                    'X': node['X'],
                    'Y': node['Y'],
                    'Capacity': 100,  # Initial capacity
                    'New': True
                })
            population.append(service_points)
    else:
        service_points = data['Service Point Locations'][['Location ID', 'X', 'Y']].to_dict(orient='records')
        daily_pickups_matrix = data['Service Point Parcels Picked Up']

        for sp in service_points:
            location_id = sp['Location ID']
            daily_pickups_sp = daily_pickups_matrix[location_id]
            sp['Capacity'] = np.percentile(daily_pickups_sp, 95)  # Set capacity to 95th percentile of daily pickups
            sp['New'] = False

        initial_solution = service_points
        population = [initial_solution]
        for _ in range(INITIAL_POPULATION_SIZE - 1):
            population.append(mutate(initial_solution, data, INITIAL_MUTATION_RATE, mode))

    return population


def roulette_wheel_selection(population, fitnesses):
    max_fitness = sum(fitnesses)
    pick = random.uniform(0, max_fitness)
    current = 0
    for individual, fitness in zip(population, fitnesses):
        current += fitness
        if current > pick:
            return individual
    return population[-1]


def crossover(parent1, parent2):
    cut = random.randint(0, len(parent1) - 1)
    child1 = parent1[:cut] + parent2[cut:]
    child2 = parent2[:cut] + parent1[cut:]
    return child1, child2


def mutate(solution, data, mutation_rate, mode):
    service_points = solution.copy()
    existing_node_ids = [sp['Location ID'] for sp in service_points]
    all_node_ids = data['Nodes']['NODE ID'].tolist()

    if random.random() < mutation_rate:
        if mode == "adjustment":
            # In adjustment mode, limit the changes to minor adjustments
            if random.random() < 0.5 and len(service_points) > 1:
                # Remove a service point
                index = random.randint(0, len(service_points) - 1)
                del service_points[index]
            else:
                # Add a new service point with controlled probability
                available_node_ids = list(set(all_node_ids) - set(existing_node_ids))
                if available_node_ids:
                    new_node_id = random.choice(available_node_ids)
                    new_sp = data['Nodes'][data['Nodes']['NODE ID'] == new_node_id].iloc[0]
                    new_sp_id = new_node_id
                    new_sp_capacity = 100  # Set a default capacity for new service points
                    service_points.append({
                        'Location ID': new_sp_id,
                        'X': new_sp['X'],
                        'Y': new_sp['Y'],
                        'Capacity': new_sp_capacity,
                        'New': True
                    })
        else:
            # In optimal mode, allow more aggressive changes
            if random.random() < 0.5 and len(service_points) > 1:
                # Remove a service point
                index = random.randint(0, len(service_points) - 1)
                del service_points[index]
            else:
                # Add a new service point
                available_node_ids = list(set(all_node_ids) - set(existing_node_ids))
                if available_node_ids:
                    new_node_id = random.choice(available_node_ids)
                    new_sp = data['Nodes'][data['Nodes']['NODE ID'] == new_node_id].iloc[0]
                    new_sp_id = new_node_id
                    new_sp_capacity = 100  # Set a default capacity for new service points
                    service_points.append({
                        'Location ID': new_sp_id,
                        'X': new_sp['X'],
                        'Y': new_sp['Y'],
                        'Capacity': new_sp_capacity,
                        'New': True
                    })

    if random.random() < mutation_rate:
        # Adjust capacity of a random service point
        index = random.randint(0, len(service_points) - 1)
        service_points[index]['Capacity'] = max(100, int(service_points[index]['Capacity'] * (
                1 + random.uniform(-0.2, 0.2))))  # Adjust capacity by +/- 20%

    # Ensure no duplicate service points
    unique_service_points = []
    seen = set()
    for sp in service_points:
        if sp['Location ID'] not in seen:
            unique_service_points.append(sp)
            seen.add(sp['Location ID'])

    return unique_service_points


def evaluate_population(population, data, model_pickup, model_delivery, mode):
    results = [fitness(ind, data, model_pickup, model_delivery, mode) for ind in population]
    fitness_values = [result[0] for result in results]
    operational_costs = [result[1] for result in results]
    bounce_rates = [result[2] for result in results]
    return fitness_values, operational_costs, bounce_rates


def adaptive_mutation_rate(generation, max_generations, initial_rate=0.1, final_rate=0.01, mode="optimal"):
    if mode == "adjustment":
        initial_rate = 0.15  # Slightly higher initial mutation rate for adjustment mode
    return initial_rate * (1 - (generation / max_generations)) + final_rate * (generation / max_generations)


def log_generation_info(generation, num_generations, best_fitness, avg_fitness, best_operational_cost,
                        avg_operational_cost, mutation_rate, population_size, best_solution, best_bounce_rates):
    avg_bounce_rate = np.mean(best_bounce_rates) if best_bounce_rates else 0
    logging.info(
        f"Generation {generation + 1}/{num_generations} | Best Fitness: {best_fitness:.2f} | Avg Fitness: {avg_fitness:.2f} | "
        f"Best Operational Cost: {best_operational_cost:.2f} | Avg Operational Cost: {avg_operational_cost:.2f} | "
        f"Mutation Rate: {mutation_rate:.4f} | Population Size: {population_size} | Number of Service Points: {len(best_solution)} | "
        f"Avg Bounce Rate: {avg_bounce_rate:.4f} | Avg Capacity: {np.mean([sp['Capacity'] for sp in best_solution]):.2f}")
    if (generation + 1) % 10 == 0:
        node_ids = [sp['Location ID'] for sp in best_solution]
        logging.info(f"Generation {generation + 1} | Service Point Node IDs: {node_ids}")


def genetic_algorithm(data, model_pickup, model_delivery, mode="optimal"):
    population_size = INITIAL_POPULATION_SIZE
    population = create_initial_population(data, mode)
    best_solution = population[0]
    best_fitness, best_operational_cost, best_bounce_rates = fitness(best_solution, data, model_pickup, model_delivery,
                                                                     mode)

    for generation in range(NUM_GENERATIONS):
        start_time = time.time()
        fitnesses, operational_costs, bounce_rates = evaluate_population(population, data, model_pickup, model_delivery,
                                                                         mode)
        avg_fitness = np.mean(fitnesses)
        avg_operational_cost = np.mean(operational_costs)
        current_best_fitness = min(fitnesses)
        mutation_rate = adaptive_mutation_rate(generation, NUM_GENERATIONS, INITIAL_MUTATION_RATE, FINAL_MUTATION_RATE,
                                               mode)

        if current_best_fitness < best_fitness:
            best_fitness = current_best_fitness
            best_solution = population[fitnesses.index(current_best_fitness)]
            best_operational_cost = operational_costs[fitnesses.index(current_best_fitness)]
            best_bounce_rates = bounce_rates[fitnesses.index(current_best_fitness)]

        elite_indices = np.argsort(fitnesses)[:ELITISM_SIZE]
        elites = [population[i] for i in elite_indices]

        new_population = elites.copy()
        while len(new_population) < population_size:
            parent1 = roulette_wheel_selection(population, fitnesses)
            parent2 = roulette_wheel_selection(population, fitnesses)
            child1, child2 = crossover(parent1, parent2)
            child1 = mutate(child1, data, mutation_rate, mode)
            child2 = mutate(child2, data, mutation_rate, mode)
            new_population.append(child1)
            new_population.append(child2)

        population = new_population[:population_size]

        log_generation_info(generation, NUM_GENERATIONS, best_fitness, avg_fitness, best_operational_cost,
                            avg_operational_cost, mutation_rate, population_size, best_solution, best_bounce_rates)
        logging.info(
            f"Generation {generation + 1}/{NUM_GENERATIONS} | Fitness Evaluation Time: {time.time() - start_time:.2f} seconds")

    return best_solution


def calculate_current_network_cost(data):
    service_points = data['Service Point Locations'][['Location ID', 'X', 'Y']].to_dict(orient='records')
    daily_pickups_matrix = data['Service Point Parcels Picked Up']

    for sp in service_points:
        location_id = sp['Location ID']
        daily_pickups_sp = daily_pickups_matrix[location_id]
        sp['Capacity'] = np.percentile(daily_pickups_sp, 95)  # Set capacity to 95th percentile of daily pickups
        sp['New'] = False

    predicted_pickups, predicted_deliveries = preprocess_and_predict(service_points)
    total_cost, operational_cost = calculate_total_cost(service_points, predicted_pickups, predicted_deliveries,
                                                        mode="adjustment")

    # Include the fixed cost for all existing service points in the current network
    total_cost += FIXED_COST_PER_SERVICE_POINT * len(service_points)

    return total_cost, operational_cost


# Visualization of the final solutions
def plot_network(solution, title):
    plt.figure(figsize=(12, 12))
    pos = {node: (data['Nodes'].loc[data['Nodes']['NODE ID'] == node, 'X'].values[0],
                  data['Nodes'].loc[data['Nodes']['NODE ID'] == node, 'Y'].values[0])
           for node in G.nodes()}
    nx.draw(G, pos, node_size=10, edge_color='grey', alpha=0.5, with_labels=False)
    service_point_ids = [sp['Location ID'] for sp in solution]
    nx.draw_networkx_nodes(G, pos, nodelist=service_point_ids, node_color='red', node_size=50)
    plt.title(title)
    plt.show()


def run_genetic_algorithm(mode):
    return genetic_algorithm(data, model_pickup, model_delivery, mode)


def main():
    # Calculate the cost of the current network
    current_total_cost, current_operational_cost = calculate_current_network_cost(data)
    logging.info(f"Current Network Total Cost: {current_total_cost}")
    logging.info(f"Current Network Operational Cost: {current_operational_cost}")

    # Use ThreadPoolExecutor to run both modes in parallel
    with ThreadPoolExecutor() as executor:
        future_optimal = executor.submit(run_genetic_algorithm, "optimal")
        future_adjustment = executor.submit(run_genetic_algorithm, "adjustment")

        best_solution_optimal = future_optimal.result()
        best_solution_adjustment = future_adjustment.result()

    logging.info(f"Best solution (optimal): {best_solution_optimal}")
    logging.info(f"Best solution (adjustment): {best_solution_adjustment}")

    # Calculate cost savings
    optimal_total_cost = fitness(best_solution_optimal, data, model_pickup, model_delivery, mode="optimal")[0]
    adjustment_total_cost = fitness(best_solution_adjustment, data, model_pickup, model_delivery, mode="adjustment")[0]
    optimal_operational_cost = fitness(best_solution_optimal, data, model_pickup, model_delivery, mode="optimal")[1]
    adjustment_operational_cost = \
    fitness(best_solution_adjustment, data, model_pickup, model_delivery, mode="adjustment")[
        1]

    savings_optimal_total = current_total_cost - optimal_total_cost
    savings_adjustment_total = current_total_cost - adjustment_total_cost

    logging.info(f"Savings with optimal network (total): {savings_optimal_total}")
    logging.info(f"Savings with adjusted network (total): {savings_adjustment_total}")
    plot_network(best_solution_optimal, "Optimal Solution Network")
    plot_network(best_solution_adjustment, "Adjusted Solution Network")


if __name__ == '__main__':
    main()
