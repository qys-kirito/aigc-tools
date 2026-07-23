// 可选：放到 Unity 工程 Assets/Editor/ 下
// 作用：选中 AIGC_Import 里的图时，一键设成 Sprite（小白可不用，手动改也行）
//
// 用法：
// 1. 在 Unity 的 Assets 下新建文件夹 Editor（没有就建）
// 2. 把本文件放进 Assets/Editor/
// 3. 菜单栏出现：AIGC → 将选中纹理设为 Sprite

#if UNITY_EDITOR
using UnityEditor;
using UnityEngine;

public static class AigcSpriteSetup
{
    [MenuItem("AIGC/将选中纹理设为 Sprite")]
    public static void SetSelectedAsSprite()
    {
        foreach (var obj in Selection.objects)
        {
            var path = AssetDatabase.GetAssetPath(obj);
            if (string.IsNullOrEmpty(path))
                continue;

            var importer = AssetImporter.GetAtPath(path) as TextureImporter;
            if (importer == null)
                continue;

            importer.textureType = TextureImporterType.Sprite;
            importer.spriteImportMode = SpriteImportMode.Single;
            importer.SaveAndReimport();
            Debug.Log($"已设为 Sprite: {path}");
        }
    }
}
#endif
