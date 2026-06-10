#######
## Creacion del ambiente
#######

'''
Estructura

# define class for environment
class CarEnv(gym.Env):
	CLASS costants
	
	def __init__(self):
		super(CarEnv, self).__init__()
        # Define action and observation space
        self.action_space = ...
        # First discrete variable with 9 possible actions for steering with middle being straight
        # Second discrete variable with 4 possible actions for throttle/braking

        # Define observation:
		self.observation_space = ...
		
        # connect to sim, spawn a car ....
        self.client = carla.Client("localhost", 2000)
		self.client.set_timeout(4.0)
			
	def step(self, action):
		# process latest from this step
		
		reward = 0
		done = False
		# define reward
        # if found episode end (collision), done = True and cleanup

		return observation(camera), reward, done, {}	#curly brackets - empty dictionary required by SB3 format

	def reset(self):
        # spawn a car, attach sensors etc
		return observation(camera)

El espacio es continuo y PPO lo identifica por medio de como esta instanciado el espacio de acciones.

Se definio un PUNTO A y un PUNTO B, entonces el coche deberia de seguir una ruta para llegar a ese destino

'''


## BIBLIOTECAS ##

import random
import time
import numpy as np
import math 
import cv2
import gym
from gym import spaces
import carla


## CONSTANTES GLOBALES ##
HEIGHT = 80
WIDTH = 160
N_CHANNELS = 3

MAX_VELOCITY = 30
MIN_VELOCITY = 5

SECONDS_PER_EPISODE = 25

SHOW_PREVIEW = True

EPISODE_DURATION = 5000

checkpoint_frequency = 100

class CarEnv(gym.Env):

    SHOW_CAMERA = SHOW_PREVIEW
    STEER_AMT = 1.0
    im_width = WIDTH
    im_height = HEIGHT
    front_camera = None
    CAMERA_POS_Z = 1.3 
    CAMERA_POS_X = 1.4
    max_distance_from_center = 3
    distance_from_center = float(0.0)

    def __init__(self, no_render=True):
        super(CarEnv, self).__init__()
        ########################
        ## CONFIGURACION DEL ENTORNO
        ########################

        self.client = carla.Client("localhost", 2000)
        self.world = self.client.get_world()
        self.settings = self.world.get_settings()
        self.settings.no_rendering_mode = no_render
        self.world.apply_settings(self.settings)
        self.map = self.world.get_map()

        self.start_pointa_A = carla.Transform(
            carla.Location(x=-103.6, y=46.4, z=0.6),
            carla.Rotation(pitch=0.000000,
                           yaw=270,
                           roll=0.000000)
        )

        self.start_pointa_B = carla.Transform(
            carla.Location(x=99.6, y=-6.4, z=0.6),
            carla.Rotation(pitch=0.000000,
                           yaw=90,
                           roll=0.000000)
        )

        self.total_distance = int(self.start_pointa_A.location.distance(self.start_pointa_B.location))
        self.fresh_start = True
        self.checkpoint_waypoint_index = 0
        self.current_waypoint_index = 0
        self.checkpoint_frequency = checkpoint_frequency
        self.angle = float(0.0)

        ########################
        ## ESPACIO DE ACCIONES AHORA CONTINUO
        ########################
        # - 3 opciones para aceleración/desaceleración: [-5, 0, +5]
        # - 9 opciones para dirección: [-0.2, 0, +0.2]
        #self.action_space = spaces.MultiDiscrete([10, 9])
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0]),       # throttle between 0 and 1, steer between -1 and 1
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )

        #############################
        ## ESPACIO DE OBSERVACIONES
        #############################
        '''
            Para este caso las observaciones van a corresponder imagenes
        '''
        self.observation_space = spaces.Box(low=0.0, high=1.0,
                                            shape=(HEIGHT, WIDTH, N_CHANNELS), dtype=np.float32)
        

        #######################
        ## DEFINIENDO EL AUTO
        #######################
        self.blueprint_library = self.world.get_blueprint_library()
        self.model_3 = self.blueprint_library.filter("model3")[0]


    def cleanup(self):
        '''
            Limpiar el simulador y las pantallas
        '''
        for sensor in self.world.get_actors().filter('*sensor*'):
            sensor.destroy()
        for actor in self.world.get_actors().filter('*vehicle*'):
            actor.destroy()
        cv2.destroyAllWindows()
    
    def vector(self, v):
        if isinstance(v, carla.Location) or isinstance(v, carla.Vector3D):
            return np.array([v.x, v.y, v.z])
        elif isinstance(v, carla.Rotation):
            return np.array([v.pitch, v.yaw, v.roll])

    ###########################
    ## FUNCIONES ADICIONALES PARA REWARDS
    ###########################
    def distance_to_line(self, A, B, p):
        num   = np.linalg.norm(np.cross(B - A, A - p))
        denom = np.linalg.norm(B - A)
        if np.isclose(denom, 0):
            return np.linalg.norm(p - A)
        return num / denom
    
    def angle_diff(self, v0, v1):
        angle = np.arctan2(v1[1], v1[0]) - np.arctan2(v0[1], v0[0])
        if angle > np.pi: angle -= 2 * np.pi
        elif angle <= -np.pi: angle += 2 * np.pi
        return angle
    


    def reward(self, lock_duration, kmh, distancia_recorrida):
        '''
            Rewards: 
            1. quitar 0.1 por cada frame, para que el auto no se quede quieto
            2. Se va modelar usando la distancias de frenado seguro, en caso de sobrepasar se da una recompensa negativa
            3. En caso de chocar recompensar negativamente
            4. Entre mas se avanza, se va recompensando. Esto seria ver como, tal vez con las coordenadas del vehiculo
        '''
        
        reward = 0
        done = False

        ## Castigar por cada frame ##
        reward -= 0.0001

        ##########
        ## Este conjunto permite reiniciar en caso de que el auto se aleje demasiado del comportamiento esperado ##
        ##########
        self.current_waypoint = self.route_waypoints[ self.current_waypoint_index    % len(self.route_waypoints)]
        self.next_waypoint = self.route_waypoints[(self.current_waypoint_index+1) % len(self.route_waypoints)]
        self.location = self.vehicle.get_location()
        
        self.distance_from_center = self.distance_to_line(self.vector(self.current_waypoint.transform.location),self.vector(self.next_waypoint.transform.location),self.vector(self.location))

        if len(self.collision_hist) != 0:
            reward -= 100
            done = True
            self.cleanup()
        elif self.distance_from_center > self.max_distance_from_center:
            done = True
            reward = -15
            self.cleanup()
        elif kmh > MAX_VELOCITY:
            reward = -15
            done = True
            self.cleanup()


        # ## Steer bloqueado ##
        # if lock_duration > 3:
        #     reward -= 150

        # elif lock_duration > 1:
        #     reward -= 20

        
        ## ## Recompensa por la velocidad ##
        # if kmh < 10:
        #     reward -= 3
        # elif kmh < 15:
        #     reward -= 1
        # else:
        #     # reward +=1
        optimal_speed = 30  # km/h - ajustar según necesidad
        speed_reward = np.exp(-0.5 * ((kmh - optimal_speed)/optimal_speed)**2)
        reward += 2.0 * speed_reward

        ## Recompensa por la distancia recorrida
        ## entre mas cercano este a la meta mas recompensa recibe
        # if distancia_recorrida > 0:
        #     reward -= (1.0 - 0.9 ** distancia_recorrida) * 10
        
        # SE obtiene la diferencia entre el waypoint mas cercano al camino y el auto, para ver que tanto nos estamos desviando
        fwd = self.vector(self.vehicle.get_velocity())
        wp_fwd = self.vector(self.current_waypoint.transform.rotation.get_forward_vector())
        self.angle  = self.angle_diff(fwd, wp_fwd) # angulo
        
        centering_factor = max(1.0 - self.distance_from_center / self.max_distance_from_center, 0.0)
        angle_factor = max(1.0 - abs(self.angle / np.deg2rad(20)), 0.0)
        #reward += 1.0 * centering_factor * angle_factor 
        
        # Recompensa no lineal basado en el angulo y distancia del auto con respecto a la ruta
        centering_reward = np.exp(-2 * (self.distance_from_center/self.max_distance_from_center)**2)
        reward += 1.5 * centering_reward

        max_angle = np.deg2rad(20)  # Más tolerante que 20°
        angle_reward = np.exp(-2 * (abs(self.angle)/max_angle)**2)
        reward += 1.0 * angle_reward


        # Recompensa por la distancia recorrida
        progress_reward = 0.1 * distancia_recorrida / self.total_distance
        reward += progress_reward

        # Bonus por mantenerse alineado a la ruta
        if centering_reward > 0.8 and angle_reward > 0.8 and speed_reward > 0.8:
            reward += 0.5


        return reward, done, centering_factor


    def step(self, action):
        self.step_counter +=1
        self.fresh_start = False

        done = False
        #aceleraciones = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        #steers = [-0.9, -0.25, -0.1, -0.05, 0.0, 0.05, 0.1, 0.25, 0.9]

        #aceleracion = aceleraciones[action[0]] # 0: -5, 1: 0, 2: +5
        #steer = steers[action[1]]
        aceleracion = float(np.clip(action[0], 0.0, 1.0))
        steer = float(np.clip(action[1], -1.0, 1.0))


        if aceleracion > MAX_VELOCITY:
            aceleracion = MAX_VELOCITY

        ###############
        ## ACTUALIZANDO LOS PARAMETROS
        ###############
        # control = self.vehicle.get_control()
        # throttle = control.throttle
        # current_velocity = self.vehicle.get_velocity()
        # new_velocity = current_velocity + aceleracion
        self.vehicle.apply_control(carla.VehicleControl(throttle=aceleracion, steer=steer, brake = 0.0))
        
        ###############
        ## Calculo de la distancia recorrida
        ###############
        v = self.vehicle.get_velocity()
        kmh = int(3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2))
        distancia_recorrida = self.initial_location.distance(self.vehicle.get_location())

        ###############
        ## Mostrando la camara en caso de un clean up
        ###############
        cam = self.front_camera
        if self.SHOW_CAMERA:
            cv2.imshow('Sem Camera',cam)
            cv2.waitKey(1)
        
        ##################################
        ## PREVENIR OSCILACIONES PELIGROSAS
        ##################################
        lock_duration = 0
        if self.steering_lock == False:
            if steer<-0.6 or steer>0.6:
                self.steering_lock = True
                self.steering_lock_start = time.time()
        else:
            if steer<-0.6 or steer>0.6:
                lock_duration = time.time() - self.steering_lock_start

        
        ##############################
        ## ACTUALIZAR WL WAYPOINT PARA CONTINUAR POR EL CAMINO
        ##############################
        if not self.fresh_start:
            if self.checkpoint_frequency is not None:
                self.checkpoint_waypoint_index = (self.current_waypoint_index // self.checkpoint_frequency) * self.checkpoint_frequency


        ###########
        ## REWARDS
        ###########
        reward, done, centering_factor = self.reward(lock_duration, kmh, distancia_recorrida)


        ############
        ## VERIFICAR SI TERMINAR EPISODIO - BASICO: solamente vamos a 
        ############
        current_location = self.vehicle.get_location()
        distancia_al_destino = current_location.distance(self.start_pointa_B.location)
        reward += 10 / (distancia_al_destino + 1e-6)

        # if self.episode_start + SECONDS_PER_EPISODE < time.time():
        #     done = True
        #     self.cleanup()
        # if distancia_al_destino < 5.0:
        #     reward += 1000
        #     done = True
        #     self.cleanup()
        # if self.step_counter >= 100000:
        #     done = True
        if self.current_waypoint_index >= len(self.route_waypoints) - 2:
            done = True
            self.fresh_start = True
            if self.checkpoint_frequency is not None:
                if self.checkpoint_frequency < self.total_distance//2:
                    self.checkpoint_frequency += 2
                else:
                    self.checkpoint_frequency = None
                    self.checkpoint_waypoint_index = 0

        ## Definiendon el estado
        state = cam/255.0 # normalizar la imagen

        if self.step_counter % 50 == 0:
            print(f'steer input from model: {steer}, throttle: {aceleracion}, reward: {reward}, distancia al route: {centering_factor}, step {self.step_counter}')

        return state, reward, done, {}
    

    def reset(self):
        ##############
        ## REINICIANDO VARIABLES
        ##############
        self.cleanup()
        self.collision_hist = []
        self.actor_list = []
        #self.transform = random.choice(self.world.get_map().get_spawn_points())
        # self.transform = self.world.get_map().get_spawn_points()[0]
        self.transform = carla.Transform(
            carla.Location(x=-103.6, y=46.4, z=0.6),
            carla.Rotation(pitch=0.000000,
                           yaw=270,
                           roll=0.000000)
        )
        self.vehicle = None
        self.max_distance_from_center = 3
        self.distance_from_center = float(0.0)


        #####################
        ## ESTABLACER CARRO DEL AGENTE
        ######################
        while self.vehicle is None:
            try:
                self.vehicle = self.world.spawn_actor(self.model_3, self.transform)
                #print(self.vehicle)
            except:
                pass

        self.actor_list.append(self.vehicle)
        self.initial_location = self.vehicle.get_location()

        
        ###################################
        ## CREAR CAMINO A SEGUIR POR EL AGENTE
        ##################################

        # Se recorre la distancia para crear el camino a recorrer
        if self.fresh_start:
            self.current_waypoint_index = 0
            self.route_waypoints = list()
            self.waypoint = self.map.get_waypoint(self.vehicle.get_location(), project_to_road=True, lane_type=(carla.LaneType.Driving))
            current_waypoint = self.waypoint
            self.route_waypoints.append(current_waypoint)
            for x in range(self.total_distance):
                next_waypoint = current_waypoint.next(1.0)[0]
                self.route_waypoints.append(next_waypoint)
                current_waypoint = next_waypoint
        else:
            # se teletransporta al waypoint mas cercano en caso de que siga el episodio
            waypoint = self.route_waypoints[self.checkpoint_waypoint_index % len(self.route_waypoints)]
            transform = waypoint.transform
            self.vehicle.set_transform(transform)
            self.current_waypoint_index = self.checkpoint_waypoint_index


        # dibujando ruta
        for waypoint in self.route_waypoints:
            self.world.debug.draw_string(waypoint.transform.location, "^", 
                               draw_shadow=False,  # Nota: corregí "draw_shador" a "draw_shadow"
                               color=carla.Color(r=0, g=0, b=255), 
                               life_time=600.0, 
                               persistent_lines=True)


        ##########################
        ## VOLVIENDO A ESTABLECER LA CAMARA
        ##########################
        self.sem_cam = self.blueprint_library.find('sensor.camera.semantic_segmentation')
        self.sem_cam.set_attribute("image_size_x", f"{self.im_width}")
        self.sem_cam.set_attribute("image_size_y", f"{self.im_height}")
        self.sem_cam.set_attribute("fov", f"90")


        ## Esta funcion sera usada para ir tomando los estados por medio del listen 
        camera_init_trans = carla.Transform(carla.Location(z=self.CAMERA_POS_Z,x=self.CAMERA_POS_X))
        self.sensor = self.world.spawn_actor(self.sem_cam, camera_init_trans, attach_to=self.vehicle)
        self.actor_list.append(self.sensor)
        self.sensor.listen(lambda data: self.process_img(data))


        # Poniendo tiempo para el reinicio
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))
        time.sleep(2)


        ################
        ## REESTABLECER LA CAMARA PARA VISUALIZARLA 
        ################
        if self.SHOW_CAMERA:
            cv2.namedWindow('Sem Camera',cv2.WINDOW_AUTOSIZE)
            cv2.imshow('Sem Camera', self.front_camera)
            cv2.waitKey(1)
        

        ##################
        ## ESTABLECIENDO SENSOR PARA COLISIONES
        ##################
        colsensor = self.blueprint_library.find("sensor.other.collision")
        self.colsensor = self.world.spawn_actor(colsensor, camera_init_trans, attach_to=self.vehicle)
        self.actor_list.append(self.colsensor)
        self.colsensor.listen(lambda event: self.collision_data(event))


        ## TIEMPO HASTA OBTENER LA CAMARA FRONTAL
        while self.front_camera is None:
            time.sleep(0.01)


        self.episode_start = time.time()
        self.steering_lock = False
        self.steering_lock_start = None
        self.step_counter = 0
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))

        return self.front_camera/255.0 # Normalizar
    

    def process_img(self,image):
        image.convert(carla.ColorConverter.CityScapesPalette)
        i = np.array(image.raw_data)
        i = i.reshape((self.im_height, self.im_width, 4))[:, :, :3]
        self.front_camera = i


    def collision_data(self,event):
        self.collision_hist.append(event)