#!/usr/bin/env python3
"""
人脸数据库管理工具
"""

import sqlite3
import os
import sys

db_path = "/home/chery/yuan_ws/src/helmet_detection_cpp/face_db.db"

def show_menu():
    """显示主菜单"""
    print("\n" + "="*50)
    print("        人脸数据库管理工具")
    print("="*50)
    print("\n当前数据库内容：")
    show_database_info()
    
    print("\n请选择管理选项：")
    print("  1. 清空所有数据（删除所有用户记录）")
    print("  2. 重置所有计数为0（保留用户记录，重置违规次数）")
    print("  3. 删除特定用户（根据用户名删除）")
    print("  4. 重置特定用户计数（将指定用户的违规次数设为0）")
    print("  5. 删除低频用户（删除违规次数小于N的用户）")
    print("  6. 仅删除照片，保留数据库记录")
    print("  7. 完全清理（数据库+照片全部删除）")
    print("  0. 退出")
    print("="*50)

def show_database_info():
    """显示数据库当前状态"""
    if not os.path.exists(db_path):
        print("  数据库文件不存在")
        return
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT id, name, count, last_time FROM faces ORDER BY id;")
        rows = cursor.fetchall()
        
        if not rows:
            print("  数据库为空")
            return
        
        print(f"  {'ID':<5} {'姓名':<10} {'违规次数':<10} {'最后更新'}")
        print("  " + "-"*50)
        for row in rows:
            print(f"  {row[0]:<5} {row[1]:<10} {row[2]:<10} {row[3]}")
        
        cursor.execute("SELECT COUNT(*) FROM faces;")
        total = cursor.fetchone()[0]
        print(f"\n  总用户数：{total}")
        
        cursor.execute("SELECT SUM(count) FROM faces;")
        total_violations = cursor.fetchone()[0] or 0
        print(f"  总违规次数：{total_violations}")
        
    except sqlite3.Error as e:
        print(f"  错误：{e}")
    finally:
        conn.close()

def clear_all_data():
    """选项1：清空所有数据"""
    confirm = input("\n警告：这将删除所有用户记录！确认删除？(y/n): ")
    if confirm.lower() == 'y':
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        try:
            cursor.execute("DELETE FROM faces;")
            conn.commit()
            print("✓ 所有数据已清空")
        except sqlite3.Error as e:
            print(f"✗ 错误：{e}")
        finally:
            conn.close()
    else:
        print("已取消操作")

def reset_all_counts():
    """选项2：重置所有计数为0"""
    confirm = input("\n确认将所有用户违规次数重置为0？(y/n): ")
    if confirm.lower() == 'y':
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        try:
            cursor.execute("UPDATE faces SET count=0, last_time=datetime('now');")
            affected = cursor.rowcount
            conn.commit()
            print(f"✓ 已重置 {affected} 个用户的计数")
        except sqlite3.Error as e:
            print(f"✗ 错误：{e}")
        finally:
            conn.close()
    else:
        print("已取消操作")

def delete_specific_user():
    """选项3：删除特定用户"""
    user_name = input("\n请输入要删除的用户名（如 User_1）: ").strip()
    if not user_name:
        print("✗ 用户名不能为空")
        return
    
    # 先检查用户是否存在
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT name FROM faces WHERE name=?;", (user_name,))
        if not cursor.fetchone():
            print(f"✗ 用户 {user_name} 不存在")
            return
        
        confirm = input(f"确认删除用户 {user_name}？(y/n): ")
        if confirm.lower() == 'y':
            cursor.execute("DELETE FROM faces WHERE name=?;", (user_name,))
            conn.commit()
            print(f"✓ 用户 {user_name} 已删除")
        else:
            print("已取消操作")
    except sqlite3.Error as e:
        print(f"✗ 错误：{e}")
    finally:
        conn.close()

def reset_specific_user_count():
    """选项4：重置特定用户计数"""
    user_name = input("\n请输入要重置的用户名（如 User_1）: ").strip()
    if not user_name:
        print("✗ 用户名不能为空")
        return
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT name, count FROM faces WHERE name=?;", (user_name,))
        result = cursor.fetchone()
        if not result:
            print(f"✗ 用户 {user_name} 不存在")
            return
        
        current_count = result[1]
        confirm = input(f"用户 {user_name} 当前违规次数为 {current_count}，确认重置为0？(y/n): ")
        if confirm.lower() == 'y':
            cursor.execute("UPDATE faces SET count=0, last_time=datetime('now') WHERE name=?;", (user_name,))
            conn.commit()
            print(f"✓ 用户 {user_name} 的计数已重置为0")
        else:
            print("已取消操作")
    except sqlite3.Error as e:
        print(f"✗ 错误：{e}")
    finally:
        conn.close()

def delete_low_freq_users():
    """选项5：删除低频用户"""
    try:
        threshold = int(input("\n请输入违规次数阈值（删除违规次数小于N的用户）: "))
        if threshold < 0:
            print("✗ 阈值必须大于等于0")
            return
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 先查看会删除哪些用户
        cursor.execute("SELECT name, count FROM faces WHERE count < ? ORDER BY count;", (threshold,))
        users_to_delete = cursor.fetchall()
        
        if not users_to_delete:
            print(f"✗ 没有违规次数小于 {threshold} 的用户")
            conn.close()
            return
        
        print(f"\n将删除以下 {len(users_to_delete)} 个用户：")
        for user, count in users_to_delete:
            print(f"  - {user} (违规次数: {count})")
        
        confirm = input(f"\n确认删除这些用户？(y/n): ")
        if confirm.lower() == 'y':
            cursor.execute("DELETE FROM faces WHERE count < ?;", (threshold,))
            deleted = cursor.rowcount
            conn.commit()
            print(f"✓ 已删除 {deleted} 个低频用户")
        else:
            print("已取消操作")
        
        conn.close()
    except ValueError:
        print("✗ 请输入有效的数字")
    except sqlite3.Error as e:
        print(f"✗ 错误：{e}")

def delete_photos_only():
    """选项6：仅删除照片"""
    photo_dir = "/home/chery/yuan_ws/src/helmet_detection_cpp/user_photos"
    
    if not os.path.exists(photo_dir):
        print(f"✗ 照片目录不存在：{photo_dir}")
        return
    
    # 统计照片数量
    photos = [f for f in os.listdir(photo_dir) if f.endswith('.jpg') or f.endswith('.png')]
    
    if not photos:
        print("✗ 照片目录为空")
        return
    
    print(f"\n将删除 {len(photos)} 张照片")
    
    confirm = input("\n确认删除所有照片？(y/n): ")
    if confirm.lower() == 'y':
        try:
            for photo in photos:
                os.remove(os.path.join(photo_dir, photo))
            print(f"✓ 已删除 {len(photos)} 张照片")
        except Exception as e:
            print(f"✗ 错误：{e}")
    else:
        print("已取消操作")

def clear_all():
    """选项7：完全清理"""
    confirm = input("\n警告：这将完全删除数据库和所有照片！确认清理？(yes/no): ")
    if confirm.lower() != 'yes':
        print("已取消操作（需要输入 'yes' 确认）")
        return
    
    # 删除数据库
    if os.path.exists(db_path):
        try:
            os.remove(db_path)
            print("✓ 数据库已删除")
        except Exception as e:
            print(f"✗ 删除数据库失败：{e}")
    else:
        print("⚠ 数据库文件不存在")
    
    # 删除照片
    photo_dir = "/home/chery/yuan_ws/src/helmet_detection_cpp/user_photos"
    if os.path.exists(photo_dir):
        try:
            photos = [f for f in os.listdir(photo_dir) if f.endswith('.jpg') or f.endswith('.png')]
            for photo in photos:
                os.remove(os.path.join(photo_dir, photo))
            print(f"✓ 已删除 {len(photos)} 张照片")
        except Exception as e:
            print(f"✗ 删除照片失败：{e}")
    else:
        print("⚠ 照片目录不存在")
    
    print("\n✓ 完全清理完成！")

def main():
    """主函数"""
    # 检查数据库是否存在
    if not os.path.exists(db_path):
        print(f"\n错误：数据库文件不存在")
        print(f"路径：{db_path}")
        sys.exit(1)
    
    while True:
        show_menu()
        choice = input("\n请输入选项 (0-7): ").strip()
        
        if choice == '0':
            print("\n退出程序")
            break
        elif choice == '1':
            clear_all_data()
        elif choice == '2':
            reset_all_counts()
        elif choice == '3':
            delete_specific_user()
        elif choice == '4':
            reset_specific_user_count()
        elif choice == '5':
            delete_low_freq_users()
        elif choice == '6':
            delete_photos_only()
        elif choice == '7':
            clear_all()
        else:
            print("\n✗ 无效选项，请重新选择")
        
        # 显示操作后的状态
        if choice != '0':
            input("\n按 Enter 继续...")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序已中断")
        sys.exit(0)