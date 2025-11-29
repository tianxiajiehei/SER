from action import detect_pose_action

if __name__ == "__main__":
    actions = detect_pose_action(display=False)  # display=True 会显示摄像头画面
    if actions:
        print("检测到的动作:", actions)
    else:
        print("没有检测到任何动作")
