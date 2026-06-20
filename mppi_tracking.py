"""
MPPI for UUV tracking control
"""

import numpy as np
import math
import copy
import torch

montion_model = 'Kinematics'
montion_model = 'Dynamics'

class Config:
  
  """ Configurations that are typically fixed throughout execution. """
  
  def __init__(self, 
               T=10, # Horizon (s)
               dt=0.1, # Length of each step (s)
               num_control_rollouts=1024, # Number of control sequences
               seed=1):
    
    # Information about your GPU
    self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    max_blocks = 65535  # Default for most GPUs
    max_rec_blocks = rec_max_control_rollouts = int(1e6)
    rec_min_control_rollouts = 100
    
    self.seed = seed
    self.T = T
    self.dt = dt
    self.num_steps = int(T/dt)

    assert T > 0
    assert dt > 0
    assert T > dt
    assert self.num_steps > 0
    
    # Number of control rollouts are currently limited by the number of blocks
    self.num_control_rollouts = num_control_rollouts
    if self.num_control_rollouts > rec_max_control_rollouts:
      self.num_control_rollouts = rec_max_control_rollouts
      print("MPPI Config: Clip num_control_rollouts to be recommended max number of {}. (Max={})".format(
        rec_max_control_rollouts, max_blocks))
    elif self.num_control_rollouts < rec_min_control_rollouts:
      self.num_control_rollouts = rec_min_control_rollouts
      print("MPPI Config: Clip num_control_rollouts to be recommended min number of {}. (Recommended max={})".format(
        rec_min_control_rollouts, rec_max_control_rollouts))

def stage_cost(x_t, target_state_ref, distance_ref, stage_cost_weight, max_bearing_body_abs, distance_i, reference_distance, speed_weight_d):
    """Calculate stage cost using PyTorch tensors"""
    x = x_t[:, 0]
    y = x_t[:, 1]
    yaw = x_t[:, 2]
    u = x_t[:, 3]
    yaw = ((yaw + 2.0 * math.pi) % (2.0 * math.pi))

    target_x = target_state_ref[0]
    target_y = target_state_ref[1]
    distance_min = distance_ref[0]
    distance_max = distance_ref[1]

    # Bearing angle in body frame
    dx = target_x - x
    dy = target_y - y
    bearing_body = torch.atan2(dy, dx) - yaw
    bearing_body = (bearing_body + math.pi) % (2 * math.pi) - math.pi

    # Stage cost components
    bearing_end = torch.abs(bearing_body) - max_bearing_body_abs
    bearing_limit = torch.exp(bearing_end)
    distance = torch.hypot(target_x - x, target_y - y)

    distance_min_limit = torch.exp(-(distance - distance_min) / distance_max)
    distance_max_limit = torch.exp(-(distance_max - distance) / distance_max)

    cost_i = torch.where(reference_distance == distance_max,
                         1 + distance_i,
                         torch.ones_like(distance))

    rkplus_cost = cost_i * torch.abs(distance - reference_distance) / distance_max

    reference_speed = u + speed_weight_d * (distance - reference_distance)
    reference_speed = torch.clamp(reference_speed, min=0.3, max=2)
    speed_cost = cost_i * torch.abs(u - reference_speed)

    stage_cost = (stage_cost_weight[0] * distance_min_limit
                  + stage_cost_weight[1] * distance_max_limit
                  + stage_cost_weight[2] * bearing_limit
                  + stage_cost_weight[3] * rkplus_cost
                  + stage_cost_weight[4] * speed_cost)

    bearing_limit_penalty = torch.where(bearing_end > 0, torch.ones_like(stage_cost), torch.zeros_like(stage_cost))
    stage_cost = stage_cost + 10 * bearing_limit_penalty

    return stage_cost


def terminal_cost(x_T, target_state_ref, distance_ref, terminal_cost_weight, max_bearing_body_abs, bearing_ref, distance_i, reference_distance):
    """Calculate terminal cost using PyTorch tensors"""
    x = x_T[:, 0]
    y = x_T[:, 1]
    yaw = x_T[:, 2]
    yaw = ((yaw + 2.0 * math.pi) % (2.0 * math.pi))

    target_x = target_state_ref[0]
    target_y = target_state_ref[1]
    distance_max = distance_ref[1]

    # Bearing angle in body frame
    dx = target_x - x
    dy = target_y - y
    bearing_body = torch.atan2(dy, dx) - yaw
    bearing_body = (bearing_body + math.pi) % (2 * math.pi) - math.pi

    # Terminal cost components
    bearing_end = torch.abs(bearing_body) - max_bearing_body_abs
    bearing_limit = torch.exp(bearing_end + 0.174)

    distance = torch.hypot(target_x - x, target_y - y)

    cost_i = torch.where(reference_distance == distance_max,
                         1 + distance_i,
                         torch.ones_like(distance))

    rkplus_cost = cost_i * torch.abs(distance - reference_distance) / distance_max

    deta = (torch.atan2(target_y - y, target_x - x) - bearing_ref + math.pi) % (2 * math.pi) - math.pi
    sigama_cost = 0.1 + torch.log(1 / (torch.abs(torch.sin(deta)) + 0.01))

    terminal_cost = (terminal_cost_weight[0] * sigama_cost
                     + terminal_cost_weight[1] * rkplus_cost
                     + terminal_cost_weight[2] * bearing_limit)

    bearing_limit_penalty = torch.where(bearing_end > 0, torch.ones_like(terminal_cost), torch.zeros_like(terminal_cost))
    terminal_cost += 10 * bearing_limit_penalty

    return terminal_cost

class MPPI_Torch(object):
  
    def __init__(self, cfg):
        # Fixed configs
        self.cfg = cfg
        self.T = cfg.T
        self.dt = cfg.dt
        self.num_steps = cfg.num_steps
        self.num_control_rollouts = cfg.num_control_rollouts
        self.device = cfg.device
        self.seed = cfg.seed

        # Initialize reuseable device variables
        self.noise_samples_d = None
        self.u_cur_d = None
        self.u_prev_d = None
        self.costs_d = None
        self.weights_d = None
        self.rng_states_d = None
        self.distance_i = 0
        self.reference_distance = 0
        self.sin_deta_i_p = None
        self.sin_deta_i_d = None

        # Other task specific params
        self.device_var_initialized = False
        self.reset()

    def reset(self):
        # Other task specific params
        self.u_seq0 = torch.zeros((self.num_steps, 2), device=self.device, dtype=torch.float32)
        self.params = None
        self.params_set = False
        self.distance_i = 0  # Reset cost_i to 0
        self.reference_distance = 0
        self.sin_deta_i_p = None
        self.sin_deta_i_d = None

        self.u_prev_d = None
        
        # Initialize all fixed-size device variables ahead of time
        self.init_device_vars_before_solving()

    def init_device_vars_before_solving(self):
        self.noise_samples_d = torch.zeros((self.num_control_rollouts, self.num_steps, 2), device=self.device, dtype=torch.float32)
        self.u_cur_d = self.u_seq0.clone()
        self.u_prev_d = self.u_seq0.clone()
        self.costs_d = torch.zeros((self.num_control_rollouts), device=self.device, dtype=torch.float32)
        self.weights_d = torch.zeros((self.num_control_rollouts), device=self.device, dtype=torch.float32)
        self.rng_states_d = torch.randint(0, 2**31-1, (self.num_control_rollouts*self.num_steps,), device=self.device)
        
        self.device_var_initialized = True

    def setup(self, params):
        # These tend to change (e.g., current robot position, the map) after each step
        self.set_params(params)

    def set_params(self, params):
        self.params = copy.deepcopy(params)
        self.params_set = True

    def check_solve_conditions(self):
        if not self.params_set:
            return False
        if not self.device_var_initialized:
            return False
        return True

    def solve(self):
        """Entry point for different algoritims"""
        if not self.check_solve_conditions():
            return
        
        return self.solve_with_nominal_dynamics()

    def move_mppi_task_vars_to_device(self):
        lambda_weight_d = torch.tensor(self.params['lambda_weight'], device=self.device)
        u_std_d = torch.tensor(self.params['u_std'], device=self.device)
        x0_d = torch.tensor(self.params['x0'], device=self.device)
        dt_d = torch.tensor(self.params['dt'], device=self.device)

        # 根据运动模式选择性地加载参数
        if montion_model == 'Dynamics':
            # LAUV parameters
            mass_d = torch.tensor(self.params['mass'], device=self.device)
            inertia_z_d = torch.tensor(self.params['inertia_z'], device=self.device)
            z_g_d = torch.tensor(self.params['z_g'], device=self.device)
            W_minus_B_d = torch.tensor(self.params['W_minus_B'], device=self.device)

            # Added mass
            added_mass_d = torch.tensor(self.params['added_mass'], device=self.device)

            # Damping coefficients
            damping_linear_d = torch.tensor(self.params['damping_linear'], device=self.device)
            damping_nonlinear_d = torch.tensor(self.params['damping_nonlinear'], device=self.device)

            # Coriolis parameters
            coriolis_params_d = torch.tensor(self.params['coriolis_params'], device=self.device)

            # Input limits for Dynamics mode (forces and moments)
            input_limits_d = torch.tensor([
                [self.params['input_limits']['min_surge_force'], self.params['input_limits']['max_surge_force']],
                [self.params['input_limits']['min_yaw_moment'], self.params['input_limits']['max_yaw_moment']]
            ], device=self.device)
        else:  # Kinematics模式
            # 在运动学模式下，这些参数不会被使用，但为了保持函数接口一致，我们创建零张量
            mass_d = torch.tensor(0.0, device=self.device)
            inertia_z_d = torch.tensor(0.0, device=self.device)
            z_g_d = torch.tensor(0.0, device=self.device)
            W_minus_B_d = torch.tensor(0.0, device=self.device)
            added_mass_d = torch.tensor([0.0, 0.0, 0.0], device=self.device)
            damping_linear_d = torch.tensor([0.0, 0.0, 0.0], device=self.device)
            damping_nonlinear_d = torch.tensor([0.0, 0.0, 0.0], device=self.device)
            coriolis_params_d = torch.tensor([0.0, 0.0], device=self.device)

            # Input limits for Kinematics mode (velocities)
            input_limits_d = torch.tensor([
                [-2.0, 2.0],  # 线速度限制 [-2.0, 2.0] m/s
                [-0.5, 0.5]   # 角速度限制 [-0.5, 0.5] rad/s
            ], device=self.device)

        # Detection limits
        max_bearing_body_abs_d = torch.tensor(self.params['max_bearing_body_abs'], device=self.device)
        distance_limits_d = torch.tensor(self.params['distance_limits'], device=self.device)

        # Target state reference
        target_state_ref_d = torch.tensor(self.params['target_state_ref'], device=self.device)
        
        # Cost weights
        stage_cost_weight_d = torch.tensor(self.params['stage_cost_weight'], device=self.device)
        terminal_cost_weight_d = torch.tensor(self.params['terminal_cost_weight'], device=self.device)
        
        # Bearing reference
        bearing_ref_d = torch.tensor(self.params['bearing_ref'], device=self.device)
        distance_i_d = torch.tensor(self.distance_i, device=self.device, dtype=torch.float32)
        reference_distance = torch.tensor(self.reference_distance, device=self.device, dtype=torch.float32)
        speed_weight_d = torch.tensor(self.params['speed_weight'], device=self.device)
        return lambda_weight_d, \
            u_std_d, x0_d, dt_d, \
            mass_d, inertia_z_d, z_g_d, W_minus_B_d, \
            added_mass_d, damping_linear_d, damping_nonlinear_d, \
            coriolis_params_d, input_limits_d, \
            max_bearing_body_abs_d, distance_limits_d, \
            target_state_ref_d, stage_cost_weight_d, \
            terminal_cost_weight_d, bearing_ref_d, distance_i_d, reference_distance, speed_weight_d

    def solve_with_nominal_dynamics(self):
        """
        Launch GPU kernels that use nominal dynamics but adjusts cost function based on worst-case linear speed.
        """
                
        lambda_weight_d, \
            u_std_d, x0_d, dt_d, \
            mass_d, inertia_z_d, z_g_d, W_minus_B_d, \
            added_mass_d, damping_linear_d, damping_nonlinear_d, \
            coriolis_params_d, input_limits_d, \
            max_bearing_body_abs_d, distance_limits_d, \
            target_state_ref_d, stage_cost_weight_d, \
            terminal_cost_weight_d, bearing_ref_d, distance_i_d,\
            reference_distance, speed_weight_d = self.move_mppi_task_vars_to_device()
        
        # Optimization loop
        for k in range(self.params['num_opt']):
            # Sample control noise
            self.sample_noise_numba(self.rng_states_d, u_std_d, self.noise_samples_d)
            
            # Rollout and compute cost
            x_curr = self.rollout_numba(
                x0_d,
                target_state_ref_d,
                distance_limits_d,
                lambda_weight_d,
                u_std_d,
                self.noise_samples_d,
                self.u_cur_d,
                mass_d,
                inertia_z_d,
                dt_d,
                z_g_d,
                W_minus_B_d,
                added_mass_d,
                damping_linear_d,
                damping_nonlinear_d,
                coriolis_params_d,
                input_limits_d,
                max_bearing_body_abs_d,
                stage_cost_weight_d,
                terminal_cost_weight_d,
                bearing_ref_d,
                self.costs_d,
                distance_i_d,
                reference_distance,
                speed_weight_d,
                montion_model
            )
            self.u_prev_d = self.u_cur_d.clone()

            # Compute cost and update the optimal control on device
            self.update_useq_numba(
                lambda_weight_d, 
                self.costs_d, 
                self.noise_samples_d, 
                self.weights_d, 
                input_limits_d,
                self.u_cur_d
            )

            # Update distance_i using mean across all rollouts
            self.distance_i = distance_i_d.mean().cpu().item()
        return self.u_cur_d.cpu().numpy()

    def shift_and_update(self, new_x0, u_cur, num_shifts=1):
        self.params["x0"] = new_x0.copy()
        self.shift_optimal_control_sequence(u_cur, num_shifts)

    def shift_optimal_control_sequence(self, u_cur, num_shifts=1):
        u_cur_shifted = torch.tensor(u_cur.copy(), device=self.device)
        u_cur_shifted[:-num_shifts] = torch.clone(u_cur_shifted[num_shifts:])
        self.u_cur_d = u_cur_shifted

    @staticmethod
    @torch.jit.script
    def rollout_numba(
            x0_d, 
            target_state_ref_d,
            distance_limits_d,
            lambda_weight_d, 
            u_std_d, 
            noise_samples_d,
            u_cur_d,
            mass_d,
            inertia_z_d,
            dt_d,
            z_g_d,
            W_minus_B_d,
            added_mass_d,
            damping_linear_d,
            damping_nonlinear_d,
            coriolis_params_d,
            input_limits_d,
            max_bearing_body_abs_d,
            stage_cost_weight_d,
            terminal_cost_weight_d,
            bearing_ref_d,
            costs_d,
            distance_i_d,
            reference_distance,
            speed_weight_d,
            motion_mode: str):
        """
        PyTorch implementation of the rollout function that simulates the system dynamics and computes costs.
        """
        # Initialize current state
        x_curr = x0_d.repeat(noise_samples_d.shape[0], 1)
        costs_d.zero_()

        timesteps = u_cur_d.shape[0]
        
        for t in range(timesteps):
            # Nominal noisy control
            v_nom = u_cur_d[t, 0] + noise_samples_d[:, t, 0]
            w_nom = u_cur_d[t, 1] + noise_samples_d[:, t, 1]  
            
            # Clip the control using input limits
            v_noisy = torch.clamp(v_nom, input_limits_d[0,0], input_limits_d[0,1])
            w_noisy = torch.clamp(w_nom, input_limits_d[1,0], input_limits_d[1,1])

            # Forward simulate
            x = x_curr[:, 0] 
            y = x_curr[:, 1]
            yaw = x_curr[:, 2]
            u = x_curr[:, 3]
            v = x_curr[:, 4]
            r = x_curr[:, 5]

            if motion_mode == "Kinematics":
                # 运动学模式下，直接使用控制输入作为速度
                du = v_noisy - u  # 速度误差
                dv = torch.zeros_like(du)  # 横向速度保持为0
                dr = w_noisy - r  # 角速度误差
            else:  # Dynamics模式
                # 动力学模式下，使用力和力矩计算加速度
                # Unpack control inputs
                f_u = v_noisy
                f_v = torch.zeros_like(f_u)
                tau_r = w_noisy

                # Added mass correction
                m_u = mass_d - added_mass_d[0]
                m_v = mass_d - added_mass_d[1] 
                I_r = inertia_z_d - added_mass_d[2]

                # Coriolis forces (set to 0 for now)
                cor_u = torch.zeros_like(f_u)
                cor_v = torch.zeros_like(f_u)

                # Dynamic equations
                du = (f_u - damping_linear_d[0]*u - damping_nonlinear_d[0]*torch.abs(u)*u + cor_u) / m_u
                dv = torch.zeros_like(du)  # Set to 0
                dr = (tau_r - damping_linear_d[2]*r - damping_nonlinear_d[2]*torch.abs(r)*r) / I_r

            # State update
            x_curr[:, 0] = x + (u * torch.cos(yaw) - v * torch.sin(yaw)) * dt_d
            x_curr[:, 1] = y + (u * torch.sin(yaw) + v * torch.cos(yaw)) * dt_d
            x_curr[:, 2] = yaw + r * dt_d
            x_curr[:, 2] = ((x_curr[:, 2] + 2.0*math.pi) % (2.0*math.pi))  # normalize theta to [0, 2*pi]
            x_curr[:, 3] = u + du * dt_d
            x_curr[:, 4] = v + dv * dt_d 
            x_curr[:, 5] = r + dr * dt_d

            # Calculate stage cost
            costs_d += stage_cost(x_curr, target_state_ref_d, distance_limits_d, stage_cost_weight_d, max_bearing_body_abs_d, distance_i_d, reference_distance, speed_weight_d)
        
        # Accumulate terminal cost 
        costs_d += terminal_cost(x_curr, target_state_ref_d, distance_limits_d, terminal_cost_weight_d, max_bearing_body_abs_d, bearing_ref_d, distance_i_d, reference_distance)

        # Add control cost
        for t in range(timesteps):
            costs_d += lambda_weight_d*(
                    (u_cur_d[t,0]/(u_std_d[0]**2))*noise_samples_d[:, t,0] + 
                    (u_cur_d[t,1]/(u_std_d[1]**2))*noise_samples_d[:, t, 1])

        return x_curr

    @staticmethod
    @torch.jit.script
    def update_useq_numba(
            lambda_weight_d,
            costs_d,
            noise_samples_d,
            weights_d,
            input_limits_d,
            u_cur_d):
        """
        PyTorch implementation of the update function that computes the optimal control sequence.
        """
        # Find minimum cost
        beta = torch.min(costs_d)
        
        # Compute weights
        weights_d = torch.exp(-1./lambda_weight_d*(costs_d-beta))
        
        # Normalize weights
        weights_d = weights_d / torch.sum(weights_d)
        
        # Update control sequence
        timesteps = u_cur_d.shape[0]
        for t in range(timesteps):
            u_cur_d[t, 0] = torch.sum(weights_d * noise_samples_d[:, t, 0])
            u_cur_d[t, 1] = torch.sum(weights_d * noise_samples_d[:, t, 1])
            
            # Clip control inputs
            u_cur_d[t, 0] = torch.clamp(u_cur_d[t, 0], input_limits_d[0,0], input_limits_d[0,1])
            u_cur_d[t, 1] = torch.clamp(u_cur_d[t, 1], input_limits_d[1,0], input_limits_d[1,1])

    @staticmethod
    @torch.jit.script
    def sample_noise_numba(rng_states, u_std_d, noise_samples_d):
        """
        PyTorch implementation of the noise sampling function.
        """
        # Generate random noise using PyTorch's random number generator
        noise_samples_d[:, :, 0] = u_std_d[0] * torch.randn_like(noise_samples_d[:, :, 0])
        noise_samples_d[:, :, 1] = u_std_d[1] * torch.randn_like(noise_samples_d[:, :, 1])


