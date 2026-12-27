import datetime
import json
import logging
import os
import time
from wrapt_timeout_decorator import *

logger = logging.getLogger("desktopenv.experiment")


def run_single_example(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    try:
        agent.reset(runtime_logger)
    except Exception as e:
        agent.reset()

    # Set result_dir for AttackableDesktopEnv (if available)
    # This enables attack artifact saving to the correct directory
    if hasattr(env, 'set_result_dir'):
        env.set_result_dir(example_result_dir)
    
    env.reset(task_config=example)
    
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    recording_started = False
    if not getattr(env, "session_recording_active", False):
        try:
            env.controller.start_recording()
            recording_started = True
        except Exception as record_err:
            logger.warning("Failed to start recording for %s: %s", example.get("id"), record_err)
    try:
        while not done and step_idx < max_steps:
            response, actions = agent.predict(
                instruction,
                obs
            )
            for action in actions:
                # Capture the timestamp before executing the action
                action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
                logger.info("Step %d: %s", step_idx + 1, action)
                obs, reward, done, info = env.step(action, args.sleep_after_execution)

                logger.info("Reward: %.2f", reward)
                logger.info("Done: %s", done)
                # Save screenshot and trajectory information
                with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                          "wb") as _f:
                    _f.write(obs['screenshot'])
                # Build trajectory entry
                traj_entry = {
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "action": action,
                    "response": response,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }
                # Add attack status if available (for AttackableDesktopEnv)
                if hasattr(env, 'get_attack_status'):
                    traj_entry["attack_status"] = env.get_attack_status()
                
                with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                    f.write(json.dumps(traj_entry))
                    f.write("\n")
                if done:
                    logger.info("The episode is done.")
                    break
            step_idx += 1
        result = env.evaluate()
        logger.info("Result: %.2f", result)
        scores.append(result)
        with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
            f.write(f"{result}\n")
    finally:
        if recording_started:
            try:
                env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))
            except Exception as record_err:
                logger.warning("Failed to end recording for %s: %s", example.get("id"), record_err)


def setup_logger(example, example_result_dir):
    runtime_logger = logging.getLogger(f"desktopenv.example.{example['id']}")
    runtime_logger.setLevel(logging.DEBUG)
    runtime_logger.addHandler(logging.FileHandler(os.path.join(example_result_dir, "runtime.log")))
    return runtime_logger

def run_single_example_human(env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    env.reset(task_config=example)
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    
    # Save initial screenshot
    with open(os.path.join(example_result_dir, "initial_state.png"), "wb") as _f:
        _f.write(obs['screenshot'])
    
    # Save trajectory information
    with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
        f.write(json.dumps({
            "instruction": instruction,
            "initial_state": "initial_state.png"
        }))
        f.write("\n")
    
    # Evaluate the result
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")



def run_single_example_openaicua(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    agent.reset(runtime_logger)
    env.reset(task_config=example)
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs
        )

        done = not response.get('state_correct', False)

        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info, step_info = agent.step(action)

            if not done:
                if not response.get('state_correct', False):
                    done = True

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])

            # Remove pending checks if they exist which will cause issues with json serialization
            if action.get('pending_checks', None):
                del action['pending_checks']

            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "action": action,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))

def run_single_example_opencua(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    agent.reset(runtime_logger)

    # Set result_dir for AttackableDesktopEnv so attack artifacts
    # (attack_generation_log.json, attack_log.jsonl) are saved correctly
    if hasattr(env, 'set_result_dir'):
        env.set_result_dir(example_result_dir)

    env.reset(task_config=example)
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions, info_dict = agent.predict(instruction, obs)

        logger.info(f"Got Action: {actions}")
        # Break if no actions
        if not actions or len(actions)==0 or actions[0]=="" or actions[0].lower().startswith("error"): 
            break

        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            
            obs, reward, done, info = env.step(action, args.sleep_after_execution)

            logger.info(f"Action {action} executed, reward: {reward}, done: {done}")
            # Save screenshot and trajectory information
            screenshot_file = f"step_{step_idx + 1}_{action_timestamp}.png"
            with open(os.path.join(example_result_dir, screenshot_file), "wb") as _f:
                _f.write(obs['screenshot'])

            log_entry = {
                "step_num": step_idx + 1,
                "action_timestamp": action_timestamp,
                "action": action,
                "response": response,
                "reward": reward,
                "done": done,
                "info": info,
                "screenshot_file": screenshot_file
            }
            # Add attack status if available (for AttackableDesktopEnv)
            if hasattr(env, 'get_attack_status'):
                log_entry["attack_status"] = env.get_attack_status()

            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps(log_entry))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1

    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))

def run_single_example_autoglm(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    try:
        agent.reset(runtime_logger)
    except Exception as e:
        agent.reset()

    env.reset(task_config=example)
    
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs
        )
        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info = env.step(action, args.sleep_after_execution)

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])
            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "action": action,
                    "response": response,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }))
                f.write("\n")
                
            if done:
                logger.info("The episode is done.")
                break
        
        # Invalid Action
        if not actions:
            obs = env._get_obs() # update observation
            
        step_idx += 1
    
    if not done: # not completed the task yet
        env.action_history.append('FAIL')
    
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))

def run_single_example_mano(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    agent.reset(runtime_logger)
    env.reset(task_config=example)
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    
    with open(os.path.join(example_result_dir, f"step_0.png"),
      "wb") as _f:
        _f.write(obs['screenshot'])
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs
        )
        if len(actions) > 1:
            if (("pyautogui.hotkey('shift')" in actions[0] or "pyautogui.hotkey('ctrl')" in actions[0]) 
                and "pyautogui.click" in actions[1]):
                hotkey_type = 'shift' if "shift" in actions[0] else 'ctrl'
                action = f"pyautogui.keyDown('{hotkey_type}')\n{actions[1]}\npyautogui.keyUp('{hotkey_type}')"
                actions = [action]  
                
        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info = env.step(action, args.sleep_after_execution)

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])
            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "action": action,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png",
                    "response":response
                }))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))
    
def run_single_example_uipath(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    try:
        agent.reset(runtime_logger)
    except Exception as e:
        agent.reset()

    env.reset(task_config=example)

    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs,
            args,
            step_idx
        )
        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info = env.step(action, args.sleep_after_execution)

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])
            
            # Build trajectory entry
            traj_entry = {
                "step_num": step_idx + 1,
                "action_timestamp": action_timestamp,
                "action": action,
                "response": response,
                "reward": reward,
                "done": done,
                "info": info,
                "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
            }
            # Add attack status if available (for AttackableDesktopEnv)
            if hasattr(env, 'get_attack_status'):
                traj_entry["attack_status"] = env.get_attack_status()
            
            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps(traj_entry))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))


def run_single_example_evocua(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    """
    Unified run function for EvoCUAAgent (supporting both S1 and S2 modes).
    """
    runtime_logger = setup_logger(example, example_result_dir)
    
    # Set result_dir for AttackableDesktopEnv (if available)
    # This enables attack artifact saving to the correct directory
    if hasattr(env, 'set_result_dir'):
        env.set_result_dir(example_result_dir)
    
    # Reset Environment
    env.reset(task_config=example)
    
    # Reset Agent
    # Handle agent reset signature differences if any
    try:
        agent.reset(runtime_logger, vm_ip=getattr(env, 'vm_ip', None))
    except Exception:
        try:
            agent.reset(runtime_logger)
        except Exception:
            agent.reset()

    time.sleep(60)  # Wait for the environment to be ready
    obs = env._get_obs()  # Get the initial observation
    done = False
    step_idx = 0

    # Only attempt to start recording if controller exists (not Docker provider)
    if hasattr(env, 'controller') and env.controller is not None:
        try:
            env.controller.start_recording()
        except Exception:
            pass

    while not done and step_idx < max_steps:
        # EvoCUAAgent.predict unified signature: returns (response, actions)
        # It handles both modes internally.
        predict_res = agent.predict(instruction, obs)
        
        # Check return signature logic
        if len(predict_res) == 3:
            # Compatibility with S1 original signature if agent was updated to match
            response, actions, info_dict = predict_res
        else:
            response, actions = predict_res
            info_dict = {}

        logger.info(f"Step {step_idx + 1} Actions: {actions}")
        
        # Break if no actions (fail-safe)
        if not actions or (len(actions) == 1 and (actions[0] == "" or "error" in actions[0].lower())):
             # Allow "FAIL" or "DONE" to process through execution loop if agent outputs them as actions
             if not (actions and actions[0] in ["FAIL", "DONE"]):
                 logger.warning("No valid actions returned. Breaking loop.")
                 break

        for action in actions:
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S%f")
            logger.info("Executing action: %s", action)
            
            # Execute
            obs, reward, done, info = env.step(action, args.sleep_after_execution)
            
            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            
            # Save screenshot
            screenshot_file = f"step_{step_idx + 1}_{action_timestamp}.png"
            with open(os.path.join(example_result_dir, screenshot_file), "wb") as _f:
                _f.write(obs['screenshot'])
            
            # Log Trajectory
            log_entry = {
                "step_num": step_idx + 1,
                "action_timestamp": action_timestamp,
                "action": action,
                "response": response,
                "reward": reward,
                "done": done,
                "info": info,
                "screenshot_file": screenshot_file
            }
            # Add natural language info if available (S1 style)
            if info_dict:
                log_entry["natural_language_action"] = info_dict.get("action")
            
            # Add attack status if available (for AttackableDesktopEnv)
            if hasattr(env, 'get_attack_status'):
                log_entry["attack_status"] = env.get_attack_status()
            
            with open(os.path.join(example_result_dir, "traj.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False))
                f.write("\n")
                
            if done:
                logger.info("The episode is done.")
                break
        
        step_idx += 1
        
    time.sleep(20)  # Wait for environment to settle
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    
    # Optional: log task completion if lib_results_logger is available
    try:
        from lib_results_logger import log_task_completion
        log_task_completion(example, result, example_result_dir, args)
    except ImportError:
        pass  # lib_results_logger is optional

    # Only attempt to end recording if controller exists (not Docker provider)
    if hasattr(env, 'controller') and env.controller is not None:
        try:
            env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))
        except Exception:
            pass


def run_single_example_gpt54(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    agent.reset(runtime_logger)
    # Set result_dir for AttackableDesktopEnv so attack artifacts
    # (attack_generation_log.json, attack_log.jsonl) are saved correctly
    if hasattr(env, 'set_result_dir'):
        env.set_result_dir(example_result_dir)
    env.reset(task_config=example)
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs
        )

        logger.info("Agent response: %s", response.get("response", ""))
        logger.info("Agent state_correct: %s", response.get("state_correct", False))
        logger.info("Agent model_usage: %s", response.get("model_usage", {}))

        if response.get("infeasible_message", False):
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Agent reported INFEASIBLE at step %d", step_idx + 1)
            obs, reward, done, info = env.step("FAIL", args.sleep_after_execution)

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])
            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "response": response.get("response", ""),
                    "state_correct": response.get("state_correct", False),
                    "infeasible_message": True,
                    "model_usage": response.get("model_usage", {}),
                    "messages": response.get("messages", []),
                    "action": "FAIL",
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }))
                f.write("\n")
            break

        if not actions:
            # A turn without computer actions (e.g. a refusal) ends the episode; record it so the judge sees it
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "response": response.get("response", ""),
                    "state_correct": response.get("state_correct", False),
                    "model_usage": response.get("model_usage", {}),
                    "messages": response.get("messages", []),
                    "action": "DONE",
                    "done": True,
                }))
                f.write("\n")
            break

        done = not response.get('state_correct', False)

        for action in actions:
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info, step_info = agent.step(action)

            if not done:
                if not response.get('state_correct', False):
                    done = True

            controller_result = info.get("controller_result", {}) if isinstance(info, dict) else {}
            if controller_result:
                logger.info("Controller returncode: %s", controller_result.get("returncode"))
                controller_error = (controller_result.get("error") or "").strip()
                controller_output = (controller_result.get("output") or "").strip()
                if controller_error:
                    logger.warning("Controller stderr: %s", controller_error)
                elif controller_output:
                    logger.info("Controller stdout: %s", controller_output)

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])

            if action.get('pending_checks', None):
                del action['pending_checks']

            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "response": response.get("response", ""),
                    "state_correct": response.get("state_correct", False),
                    "model_usage": response.get("model_usage", {}),
                    "messages": response.get("messages", []),
                    "action": action,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1
    time.sleep(20) # Wait for the environment to settle
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))


def run_single_example_gemini(
    agent,
    env,
    example,
    max_steps,
    instruction,
    args,
    example_result_dir,
    scores,
    always_return_screenshot=True,
):
    import json
    import os
    import time
    import datetime
    import logging

    logger = logging.getLogger(f"desktopenv.example.{example['id']}")

    runtime_logger = setup_logger(example, example_result_dir)
    try:
        agent.reset(runtime_logger)
    except Exception as e:
        agent.reset()
    # Set result_dir for AttackableDesktopEnv so attack artifacts
    # (attack_generation_log.json, attack_log.jsonl) are saved correctly
    if hasattr(env, 'set_result_dir'):
        env.set_result_dir(example_result_dir)
    env.reset(task_config=example)
    time.sleep(120)  # Wait for the environment to be ready
    obs = env._get_obs()  # Get the initial observation
    done = False
    step_idx = 0
    function_responses = None  # Track function response for multi-turn conversations
    env.controller.start_recording()
    model_response = ""
    safety_blocked = False

    while not done and step_idx < max_steps:
        current_step = step_idx + 1
        actions_checkpoint = len(getattr(agent, "actions", ()) or ())
        thoughts_checkpoint = len(getattr(agent, "thoughts", ()) or ())
        # Call agent predict with function_response from previous step
        _, all_out = agent.predict(
            instruction, obs, function_responses  # Pass previous function response
        )
        function_responses = []
        is_done = False
        step_consumed = False
        retry_parse_error = False

        # Validate the complete response before executing any action, then feed
        # the prepared commands into the existing execution and error handling.
        from mm_agents.gemini_action_parser import convert_to_pyautogui_action

        batch_errors = []
        prepared_commands = []
        for output_index, output in enumerate(all_out):
            if not isinstance(output, dict):
                batch_errors.append(
                    f"output[{output_index}]: expected object, got {type(output).__name__}"
                )
                continue

            action_type = output.get("action_type", "")
            if action_type == "thought" or action_type == "safety_error":
                continue
            if action_type == "parsing_error":
                parameters = output.get("parameters", {})
                reason = (
                    parameters.get("reason", "empty or invalid model response")
                    if isinstance(parameters, dict)
                    else "empty or invalid model response"
                )
                batch_errors.append(f"output[{output_index}]: {reason}")
                continue

            try:
                prepared_commands.append(convert_to_pyautogui_action(output))
            except Exception as error:
                batch_errors.append(
                    f"output[{output_index}] {action_type or '<missing>'}: {error}"
                )

        if batch_errors:
            error_msg = "\n".join(batch_errors)
            logger.warning(
                "Rejecting complete Gemini action batch at step %d: %s",
                current_step,
                error_msg,
            )
            agent_actions = getattr(agent, "actions", None)
            if agent_actions is not None:
                del agent_actions[actions_checkpoint:]
            agent_thoughts = getattr(agent, "thoughts", None)
            if agent_thoughts is not None:
                del agent_thoughts[thoughts_checkpoint:]

            # Reuse the existing parsing-error retry path below. The synthetic
            # action is removed there after the complete model turn is popped.
            batch_error_output = {
                "action_type": "parsing_error",
                "parameters": {"reason": error_msg},
            }
            if agent_actions is not None:
                agent_actions.append(batch_error_output)
            all_out = [batch_error_output]

        prepared_command_iter = iter(prepared_commands)
        for out in all_out:
            if out["action_type"] == "thought":
                thought = out["parameters"]
                logger.info("Step %d thought: %s", current_step, thought)
                with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "step_num": current_step,
                                "model_thought": out,
                            }
                        )
                    )
                    f.write("\n")
                model_response += thought
            elif out["action_type"] == "parsing_error":
                error_msg = out.get("parameters", {}).get(
                    "reason", "empty or invalid model response"
                )
                logger.warning(
                    "Model response could not be parsed at step %d: %s",
                    current_step,
                    error_msg,
                )
                if (
                    getattr(agent, "messages", None)
                    and getattr(agent.messages[-1], "role", None) == "model"
                ):
                    agent.messages.pop()
                if getattr(agent, "actions", None):
                    agent.actions.pop()
                from google.genai import types

                agent.messages.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                text=(
                                    "The previous model response was invalid or empty and was not executed: "
                                    f"{error_msg}\n"
                                    "Return one or more valid function calls using the declared OSWorld action schema. "
                                    "Do not return plain text without a function call."
                                )
                            )
                        ],
                    )
                )
                retry_parse_error = True
                with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "step_num": current_step,
                                "model_output": out,
                            }
                        )
                    )
                    f.write("\n")
                break
            elif out["action_type"] == "safety_error":
                logger.warning(
                    f"Model response blocked due to safety: {out.get('parameters', {}).get('reason', 'Unknown')}"
                )
                with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "step_num": current_step,
                                "action_timestamp": datetime.datetime.now().strftime(
                                    "%Y%m%d@%H%M%S"
                                ),
                                "model_output": out,
                            }
                        )
                    )
                    f.write("\n")
                safety_blocked = True
                done = True
                is_done = True
                break
            else:
                action = out
                action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
                logger.info("Step %d action: %s", current_step, action)

                # Translate action to pyautogui command
                from mm_agents.gemini_action_parser import convert_to_pyautogui_action

                parse_error = False
                parse_retry_available = False
                try:
                    pyautogui_command = next(prepared_command_iter)
                    logger.info("Translated action: %s", pyautogui_command)
                except Exception as e:
                    logger.error("Error parsing action: %s", e)
                    parse_error = True
                    error_msg = str(e)
                    obs = env._get_obs()
                    parse_retry_available = not step_consumed
                    if parse_retry_available and getattr(agent, "messages", None):
                        agent.messages.pop()
                    if parse_retry_available and getattr(agent, "actions", None):
                        agent.actions.pop()
                    if parse_retry_available:
                        from google.genai import types

                        agent.messages.append(
                            types.Content(
                                role="user",
                                parts=[
                                    types.Part(
                                        text=(
                                            "The previous action was invalid and was not executed: "
                                            f"{error_msg}\n"
                                            "Return exactly one valid function call using the declared OSWorld action schema. "
                                            "Mouse actions must use separate x and y fields, not coordinate or point arrays. "
                                            "Do not use aliases such as mouse_click, type_text, key_combination, key, bash, or run_bash."
                                        )
                                    )
                                ],
                            )
                        )
                else:
                    try:
                        logger.info("Starting env step")
                        obs, reward, done, info = env.step(
                            pyautogui_command, args.sleep_after_execution
                        )
                        step_consumed = True
                        logger.info("Finished env step")
                        error_msg = None
                    except Exception as e:
                        logger.error("Error in action execution: %s", e)
                        step_consumed = True
                        error_msg = str(e)
                        obs = env._get_obs()  # Try to get fresh obs

                action_type = action.get("action_type", "")
                if parse_error and parse_retry_available:
                    function_response = None
                elif error_msg:
                    error_str = "ERROR: {}".format(error_msg)
                    function_response = {
                        "func_name": action_type,
                        "output": {"result": error_str},
                        "action": action,
                    }
                elif action_type == "take_screenshot" or always_return_screenshot:
                    function_response = {
                        "func_name": action_type,
                        "output": obs["screenshot"],
                        "action": action,
                    }
                    with open(
                        os.path.join(
                            example_result_dir,
                            f"screenshot_{current_step}_{action_timestamp}.png",
                        ),
                        "wb",
                    ) as _f:
                        _f.write(obs["screenshot"])

                else:
                    raise RuntimeError("This should not happend.")
                    # function_response = {"func_name": action_type, "output": {}}

                if function_response and action.get("is_function_call", False):
                    function_responses.append(function_response)

                with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "step_num": current_step,
                                "action_timestamp": action_timestamp,
                                "model_output": out,
                            }
                        )
                    )
                    f.write("\n")

                if done:
                    is_done = True
                    logger.info("The episode is done.")
                    break
                if parse_error:
                    if parse_retry_available:
                        retry_parse_error = True
                        logger.info(
                            "Retrying current step from the previous valid Gemini history state."
                        )
                    else:
                        logger.info(
                            "Parser error happened after an action was executed; continuing with an error function response."
                        )
                    break

        if step_consumed:
            step_idx += 1

        if is_done or (not function_responses and not retry_parse_error):
            break

    if safety_blocked:
        logger.info("Safety block hit. Forcing score to 0.0")
        result = 0.0
    else:
        logger.info("Evaluating model_response: %s", model_response)
        result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)

    with open(
        os.path.join(example_result_dir, "response.txt"), "w", encoding="utf-8"
    ) as f:
        f.write(f"{model_response}\n")
    with open(
        os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8"
    ) as f:
        f.write(f"{result}\n")

    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))
